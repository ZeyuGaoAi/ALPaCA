# -*- coding:utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
import gigapath.slide_encoder as slide_encoder
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, GenerationConfig
from accelerate import Accelerator

class Attn_Net_Gated(nn.Module):
    def __init__(self, L=1024, D=256, dropout=False, heads=1):
        super().__init__()
        self.attention_a = [nn.Linear(L, D), nn.Tanh()]
        self.attention_b = [nn.Linear(L, D), nn.Sigmoid()]
        if dropout:
            self.attention_a.append(nn.Dropout(0.25))
            self.attention_b.append(nn.Dropout(0.25))
        self.attention_a = nn.Sequential(*self.attention_a)
        self.attention_b = nn.Sequential(*self.attention_b)
        self.attention_c = nn.Linear(D, heads)

    def forward(self, x, mask):
        a = self.attention_a(x)
        b = self.attention_b(x)
        A = self.attention_c(a.mul(b))  # N x heads
        A[mask == 0] = float('-inf')
        return A


class Reducer(nn.Module):
    """Instruct Embedding"""

    def __init__(
        self,
        in_chans=1536,
        embed_dim=768,
        norm_layer=None,
        bias=True,
    ):
        super().__init__()

        self.proj = nn.Linear(in_chans, embed_dim, bias=bias)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        B, L, D = x.shape
        x = self.proj(x)
        x = self.norm(x)
        return x
    
class WPathVLM(nn.Module):
    def __init__(self, llm_requires_grad, load_in_8bit, load_in_4bit, llm_name,
                 trust_remote_code, token, tokenizer, image_token_id,
                 n_heads='32,16,8', n_level=3, embed_dim=512,
                 agg_strategy='gmm,longnet', hierachical_token=True, hierachical_adaptor=True,
                 gmm_need_query=False,
                 data_cache_dir='~/.cache'):

        nn.Module.__init__(self)

        self.llm_tokenizer = tokenizer
        self.data_cache_dir = data_cache_dir
        self.llm = self.load_llm(load_in_8bit, load_in_4bit, llm_name, trust_remote_code, token)
        self.embedding_layer = self.llm.get_input_embeddings()
        self.n_heads = [int(n_head) for n_head in n_heads.split(',')]
        self.n_level = n_level
        self.agg_strategy = agg_strategy.split(',')
        self.embed_dim = embed_dim
        self.config = self.llm.config
        self.image_token_id = image_token_id  # ['<|Image|>', '<|High|>', '<|Mid|>', '<|Low|>']
        self.hierachical_token = hierachical_token
        self.hierachical_adaptor = hierachical_adaptor
        self.gmm_need_query = gmm_need_query

        ### MODEL ###
        self.reduce = Reducer(self.llm.config.hidden_size, embed_dim)

        # ABMIL: gated attention pooling per level (pure-vision baseline)
        if "abmil" in self.agg_strategy:
            size = [embed_dim, int(embed_dim / 2)]
            self.att_net = nn.ModuleList([
                Attn_Net_Gated(L=size[0], D=size[1], dropout=True, heads=self.n_heads[i])
                for i in range(self.n_level)
            ])

        # LongNet + CrossAttention
        if "longnet" in self.agg_strategy:
            self.query = nn.ParameterList([
                            nn.Parameter(torch.zeros(1, self.n_heads[i], embed_dim))
                            for i in range(self.n_level)
                        ])
            self.longnet_encoder_list = nn.ModuleList([
                slide_encoder.create_model(pretrained="", model_arch=f"gigapath_slide_enc1l512d_level{level}",
                                           in_chans=self.llm.config.hidden_size, embed_dim=embed_dim)
                for level in range(self.n_level)]).to(torch.bfloat16)  # only support bf16 flash att
            for tensor in self.query:
                nn.init.xavier_uniform_(tensor)

        # Shared resampler for everything that produces (B, n_tokens, embed_dim) tokens
        if any(s in self.agg_strategy for s in ("longnet", "abmil", "random", "kmeans")):
            self.resampler_layer = nn.Sequential(
                                            nn.LayerNorm(embed_dim),
                                            nn.Linear(embed_dim, self.llm.config.hidden_size, bias=False),
                                            nn.ReLU(),
                                            nn.Dropout(0.25),
                                        )

        # GMM adaptor (used standalone or combined with LongNet)
        if "gmm" in self.agg_strategy:
            if self.gmm_need_query:
                self.query_gmm = nn.ParameterList([
                                    nn.Parameter(torch.zeros(1, self.n_heads[i], embed_dim))
                                    for i in range(self.n_level)
                                ])
                self.query_norm_gmm = nn.LayerNorm(embed_dim, elementwise_affine=False)
                self.downsampler_gmm = nn.Sequential(
                                                        nn.LayerNorm(embed_dim*2+1),
                                                        nn.Linear(embed_dim*2+1, embed_dim, bias=False),
                                                        nn.ReLU(),
                                                        nn.Dropout(0.25),
                                                    )
                self.gmm_xatt_list = nn.ModuleList([nn.MultiheadAttention(embed_dim=embed_dim, num_heads=8, batch_first=True) 
                                                    for _ in range(self.n_level)])
                self.resampler_layer_gmm = nn.Sequential(
                                                            nn.LayerNorm(embed_dim),
                                                            nn.Linear(embed_dim, self.llm.config.hidden_size, bias=False),
                                                            nn.ReLU(),
                                                            nn.Dropout(0.25),
                                                        )
                for tensor in self.query_gmm:
                    # nn.init.normal_(tensor, mean=0.0, std=1.0) 
                    nn.init.xavier_uniform_(tensor)
            else:
                self.resampler_layer_gmm = nn.Sequential(
                                                            nn.LayerNorm(embed_dim*2+1),
                                                            nn.Linear(embed_dim*2+1, self.llm.config.hidden_size, bias=False),
                                                            nn.ReLU(),
                                                            nn.Dropout(0.25),
                                                        )
            

        # Control whether the LLM parameters are trainable
        for param in self.llm.parameters():
            param.requires_grad = llm_requires_grad

    def load_llm(self, load_in_8bit, load_in_4bit, llm_name, trust_remote_code, token):
        print("llm loading ...")
        if load_in_8bit and load_in_4bit:
            raise ValueError("You can't load the model in 8 bits and 4 bits at the same time")
        elif load_in_8bit or load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=load_in_8bit, load_in_4bit=load_in_4bit
            )
            device_map = {"": Accelerator().local_process_index}
            torch_dtype = torch.bfloat16
        else:
            device_map = None
            quantization_config = None
            torch_dtype = None

        llm = AutoModelForCausalLM.from_pretrained(
                    llm_name,
                    quantization_config=quantization_config,
                    device_map=device_map,
                    trust_remote_code=trust_remote_code,
                    torch_dtype=torch_dtype,
                    token=token,
                    use_cache=True,
                    cache_dir=self.data_cache_dir,
                )
        llm.resize_token_embeddings(len(self.llm_tokenizer))
        return llm

    def print_parameter_counts(self):
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Total number of parameters: {total_params}")
        print(f"Number of trainable parameters: {trainable_params}")

    def print_llm_parameters(self, num_params=5):
        """Print a few parameters of the LLM to check requires_grad status."""
        count = 0
        for name, param in self.llm.named_parameters():
            if count >= num_params:
                break
            print(f"Parameter name: {name}")
            print(f"Parameter requires_grad: {param.requires_grad}")
            print(f"Parameter value: {param.data.flatten()[:5]}")
            print("-" * 50)
            count += 1

    def pad_label_fusion(self, new_seq_len, labels):
        padd_len = new_seq_len - labels.size(1)
        bz = labels.size(0)
        generated_pad = torch.ones((bz, padd_len), dtype=labels.dtype).fill_(-100).to(labels.device)
        paded_seq = torch.cat((generated_pad, labels), dim=1)
        return paded_seq

    def cosine_repel_loss(self, z, eps=1e-8):
        # z: (B,T,D)
        z = z.float()
        z_n = F.normalize(z, dim=-1)
        sim = torch.matmul(z_n, z_n.transpose(1,2))  # (B,T,T)
        B,T,_ = sim.shape
        mask = ~torch.eye(T, dtype=torch.bool, device=z.device)
        sim_off = sim[:, mask].view(B, -1)   # pairwise sim
        return (sim_off ** 2).mean()   # 惩罚过高相似度

    def attn_tv_hinge(self, A, margin_tv=0.1, topk=None, eps=1e-12):
        """
        A: (B, T, N)  —— 注意力权重（未必归一化）
        margin_tv: TV 的下界 ∈ [0,1]；只惩罚“过于相似”的两条注意力
        topk: 若给定（如 256），只在每条注意力的 top-k 维上计算，显著降算量
        """
        # 归一化为概率分布（在 FP32 中计算，提升数值稳定性）
        A = (A.float()) + eps
        A = A / A.sum(dim=-1, keepdim=True)          # (B,T,N)

        # 可选：仅保留每条注意力的 top-k 维（其它置零、重新归一化）
        if topk is not None:
            k = min(topk, A.size(-1))
            vals, idx = torch.topk(A, k=k, dim=-1)
            A_masked = torch.zeros_like(A)
            A_masked.scatter_(-1, idx, vals)
            A = A_masked / (A_masked.sum(dim=-1, keepdim=True) + eps)

        # pairwise L1 sum（范围[0,2]），再换算成 TV = 0.5*L1 ∈ [0,1]
        Ai = A.unsqueeze(2)                           # (B,T,1,N)
        Aj = A.unsqueeze(1)                           # (B,1,T,N)
        l1_sum = (Ai - Aj).abs().sum(dim=-1)         # (B,T,T)
        tv = 0.5 * l1_sum                             # (B,T,T)

        # 去掉对角（自身 vs 自身）
        B, T, _ = tv.shape
        mask = ~torch.eye(T, dtype=torch.bool, device=A.device)
        tv_off = tv[:, mask].view(B, -1)              # (B, T*(T-1))

        # hinge：TV >= margin 才“够不同”，否则惩罚
        loss = F.relu(margin_tv - tv_off).mean()
        return loss

    def pad_attention_fusion(self, new_seq_len, need_pad_seq):
        """把 need_pad_seq 左侧补 1 到 new_seq_len 长度（图像段全部 attend）。"""
        bz = need_pad_seq.size(0)
        padd_len = new_seq_len - need_pad_seq.size(1)
        generated_pad = torch.ones((bz, padd_len), dtype=need_pad_seq.dtype, device=need_pad_seq.device)
        return torch.cat((generated_pad, need_pad_seq), dim=1)

    def get_wsi_embedding(self, patch_embs, patch_masks, coords, level, input_ids_instruct=None, attention_mask_instruct=None,
                          agg_strategy=None, slide_id = None, return_attn=False):

        att_loss = 0.0
        att_payload = None

        if self.hierachical_adaptor:
            adaptor_level = level
        else:
            adaptor_level = 0

        # input_ids_instruct, attention_mask_instruct for text interaction

        if agg_strategy == "abmil":
            # Pure-vision baseline: gated attention pooling per level, no text interaction.
            bz, num_patches, embedding_size = patch_embs.shape
            flat_embs = patch_embs.view(bz * num_patches, embedding_size)
            flat_masks = patch_masks.view(bz * num_patches)

            attn = self.att_net[level](flat_embs, flat_masks)              # (bz*np, n_heads)
            attn = attn.view(bz, num_patches, self.n_heads[level])
            attn = F.softmax(attn, dim=1)                                  # softmax over patches
            mapped = flat_embs.view(bz, num_patches, embedding_size)
            agged_WSI_embs = (attn.unsqueeze(-1) * mapped.unsqueeze(-2)).sum(dim=1)  # (bz, n_heads, D)

        elif agg_strategy == "random":
            # Random-image baseline: ignore patches entirely, return Gaussian noise tokens.
            bz = patch_embs.shape[0]
            agged_WSI_embs = torch.randn(bz, self.n_heads[level], self.embed_dim,
                                         device=patch_embs.device, dtype=patch_embs.dtype)

        elif agg_strategy == "kmeans":
            # Offline-clustered centroids loaded by the collator; pass through to the shared resampler.
            agged_WSI_embs = patch_embs

        elif agg_strategy == "longnet":
            patch_size_dict = {0: 1024.0, 1: 2048.0, 2: 4096.0}
            patch_size_dict = {key: torch.tensor([value]).cuda() for key, value in patch_size_dict.items()}

            query = self.query[level].repeat(patch_embs.shape[0], 1, 1)
            key_padding_mask = patch_masks.bool()
            instruct_embs = self.embedding_layer(input_ids_instruct)  # fb16 here
            instruct_embs = self.reduce(instruct_embs)

            agged_WSI_embs, xatten_weights = self.run_inference_with_slide_encoder(
                query, patch_embs,
                instruct_embs, coords,
                self_attention_mask=attention_mask_instruct,
                key_padding_mask=~key_padding_mask,
                slide_encoder_model=self.longnet_encoder_list[adaptor_level],
                patch_size=patch_size_dict[level], level=level)
            agged_WSI_embs = agged_WSI_embs.to(dtype=query.dtype)
            xatten_weights = xatten_weights.to(dtype=query.dtype)

            cos_loss = self.cosine_repel_loss(agged_WSI_embs)
            tv_loss = self.attn_tv_hinge(xatten_weights, margin_tv=0.2)
            att_loss += (cos_loss + tv_loss)

            if return_attn:
                valid_mask = patch_masks.bool()
                att_payload = {
                    "coords": coords.detach().cpu(),          # [B, T, 2]
                    "mask": valid_mask.detach().cpu(),        # [B, T] 1=valid
                    "xattn": xatten_weights.detach().cpu(),   # [B, n_heads[level], T]
                    "patch_size": patch_size_dict[level].item()
                }

        elif agg_strategy == "gmm":
            if self.gmm_need_query:
                query = self.query_gmm[level].repeat(patch_embs.shape[0], 1, 1)
                patch_embs = self.downsampler_gmm(patch_embs)
                agged_WSI_embs, xatten_weights = self.gmm_xatt_list[adaptor_level](self.query_norm_gmm(query), patch_embs, patch_embs)
                cos_loss = self.cosine_repel_loss(agged_WSI_embs)
                tv_loss = self.attn_tv_hinge(xatten_weights, margin_tv=0.2)
                att_loss += (cos_loss + tv_loss)
            else:
                agged_WSI_embs = patch_embs

        else:
            raise ValueError(f"Unsupported agg_strategy: {agg_strategy!r}. Supported: 'longnet', 'gmm', 'abmil', 'kmeans', 'random'.")

        return agged_WSI_embs, att_loss, att_payload
     
    # used in LongNet+Crossattention
    def run_inference_with_slide_encoder(self, query, tile_embeds, instruct_embs, coords, slide_encoder_model, patch_size=256,
                                         self_attention_mask=None, key_padding_mask=None,slide_id = None,level = None):
        """         
        Run inference with the slide encoder
                
        Arguments:  
        ----------  
        tile_embeds : torch.Tensor
            Tile embeddings
        coords : torch.Tensor
            Coordinates of the tiles
        slide_encoder_model : torch.nn.Module
            Slide encoder model
        """     
        if len(tile_embeds.shape) == 2:
            tile_embeds = tile_embeds.unsqueeze(0)
            coords = coords.unsqueeze(0) 
                

        slide_embeds, xatten_weights = slide_encoder_model(query, tile_embeds, instruct_embs, coords, patch_size,
                                            self_attention_mask=self_attention_mask, key_padding_mask=key_padding_mask,
                                            slide_id = slide_id, level = level)


        return slide_embeds, xatten_weights

    def get_fusion_embedding(self, input_ids, agged_WSI_embs):

        text_token_embs = self.embedding_layer(input_ids)
        image_token_emb = self.embedding_layer(torch.tensor(self.image_token_id).to(agged_WSI_embs[0].device))
        batch_image_token_emb = image_token_emb.repeat(agged_WSI_embs[0].size(0), 1, 1)

        agged_WSI_embs = torch.cat(agged_WSI_embs, dim=1)
        fusion_embs = torch.cat((batch_image_token_emb, agged_WSI_embs, text_token_embs), dim=1)
        return fusion_embs

    def get_fusion_embedding_hierarchy(self, input_ids, agged_WSI_embs):

        # 文本嵌入
        text_token_embs = self.embedding_layer(input_ids)     # [B, T_text, D]

        image_token_emb = self.embedding_layer(torch.tensor(self.image_token_id[0]).to(agged_WSI_embs[0].device))
        batch_image_token_emb = image_token_emb.repeat(agged_WSI_embs[0].size(0), 1, 1)

        mag_WSI_embs = []

        for i in range(self.n_level):
            mag_token_emb = self.embedding_layer(torch.tensor(self.image_token_id[i+1]).to(agged_WSI_embs[0].device))
            batch_mag_token_emb = mag_token_emb.repeat(agged_WSI_embs[0].size(0), 1, 1)
            # if agg_strategy == "gmm":
            #     agged_WSI_emb = self.resampler_layer_gmm(agged_WSI_embs[i])
            # else:
            #     agged_WSI_emb = self.resampler_layer(agged_WSI_embs[i])
            # print(agged_WSI_embs[i].shape)
            mag_WSI_emb = torch.cat((batch_mag_token_emb, agged_WSI_embs[i]), dim=1)
            mag_WSI_embs.append(mag_WSI_emb)

        # agged_WSI_embs = torch.cat(agged_WSI_embs, dim=1)
        # agged_WSI_embs = self.resampler_layer(agged_WSI_embs) # (bz, n_heads, 512) -> # (bz, n_heads, 4096)

        mag_WSI_embs = torch.cat(mag_WSI_embs, dim=1)
        # print("4:{}".format(torch.cuda.memory_allocated(0)))
        fusion_embs =  torch.cat((batch_image_token_emb, mag_WSI_embs, text_token_embs), dim=1)
        return fusion_embs

    def generate(self, return_attn=False, *args, **kwargs):

        attn_logs = {l: [] for l in range(self.n_level)} if return_attn else None

        generation_config = GenerationConfig(
                max_length=200,
                temperature=1.0,
                top_k=50,
                top_p=0.95,
                num_return_sequences=1,
                repetition_penalty=1.1,
                do_sample=True,
                pad_token_id=self.llm_tokenizer.eos_token_id,
                bos_token_id=self.llm_tokenizer.bos_token_id,
            )
        
        with torch.no_grad():
            input_ids = kwargs[self.agg_strategy[0]]["input_ids"] # ids for text
            text_attention_mask = kwargs[self.agg_strategy[0]]["attention_mask"]
            input_ids_instruct = kwargs[self.agg_strategy[0]]["input_ids_instruct"]
            attention_mask_instruct = kwargs[self.agg_strategy[0]]["attention_mask_instruct"]
            slide_ids = kwargs[self.agg_strategy[0]]['slide_ids']
                    
            agged_WSI_embs = []
            for level in range(self.n_level):
                agg_level = None
                att_level_payload = None

                for agg_strategy in self.agg_strategy:
                    patch_embs = kwargs[agg_strategy]["fea{}".format(level)] # embeddings for patches, fea1 (40x), fea2 (20x), fea3(10x)
                    # print('patch_embs:', patch_embs.dtype)
                    patch_attention_mask = kwargs[agg_strategy]["mask{}".format(level)] # attention masks for patches, mask1 (40x), mask2 (20x), mask3 (10x) [1, 0]->[value, empty]
                    coords = kwargs[agg_strategy]["cor{}".format(level)]
                    agged_WSI_embs_level, _, att_payload = self.get_wsi_embedding(patch_embs, patch_attention_mask, coords, level,
                                                                    input_ids_instruct = input_ids_instruct,
                                                                    attention_mask_instruct = attention_mask_instruct, 
                                                                    agg_strategy = agg_strategy,
                                                                    slide_id = slide_ids,
                                                                    return_attn=return_attn)

                    if agg_strategy != "gmm":
                        agged_WSI_embs_level = self.resampler_layer(agged_WSI_embs_level) # (bz, n_heads, 512) -> # (bz, n_heads, 4096)
                    else:
                        agged_WSI_embs_level = self.resampler_layer_gmm(agged_WSI_embs_level)
                    if agg_level is None:
                        agg_level = agged_WSI_embs_level
                    else:
                        agg_level += agged_WSI_embs_level

                    # save att
                    if att_payload is not None:
                        att_level_payload = att_payload

                agged_WSI_embs.append(agg_level)

                # save att
                if return_attn and att_level_payload is not None:
                    attn_logs[level].append(att_level_payload)

            if self.hierachical_token:
                fusion_embs = self.get_fusion_embedding_hierarchy(input_ids, agged_WSI_embs)
            else:
                fusion_embs = self.get_fusion_embedding(input_ids, agged_WSI_embs)

            text_attention_mask = self.pad_attention_fusion(fusion_embs.size(1), text_attention_mask)

            res = self.llm.generate(inputs_embeds=fusion_embs, attention_mask=text_attention_mask, generation_config=generation_config)

        generate_list = []
        for item in res:
            generation = self.llm_tokenizer.decode(item, skip_special_tokens=True)
            generate_list.append(generation)
        
        if return_attn:
            return generate_list, attn_logs
        else:
            return generate_list
    
    def forward(self, *args, **kwargs):
        input_ids = kwargs[self.agg_strategy[0]]["input_ids"]
        text_attention_mask = kwargs[self.agg_strategy[0]]["attention_mask"]
        input_ids_instruct = kwargs[self.agg_strategy[0]]["input_ids_instruct"]
        attention_mask_instruct = kwargs[self.agg_strategy[0]]["attention_mask_instruct"]
        labels = kwargs[self.agg_strategy[0]]["labels"]

        agged_WSI_embs = []
        total_att_loss = 0.0

        for level in range(self.n_level):
            agg_level = None
            for agg_strategy in self.agg_strategy:
                patch_embs = kwargs[agg_strategy]["fea{}".format(level)]
                patch_attention_mask = kwargs[agg_strategy]["mask{}".format(level)]
                coords = kwargs[agg_strategy]["cor{}".format(level)]
                agged_WSI_embs_level, att_loss, _ = self.get_wsi_embedding(
                    patch_embs, patch_attention_mask, coords, level,
                    input_ids_instruct=input_ids_instruct,
                    attention_mask_instruct=attention_mask_instruct,
                    agg_strategy=agg_strategy)
                total_att_loss += att_loss
                if agg_strategy != "gmm":
                    agged_WSI_embs_level = self.resampler_layer(agged_WSI_embs_level)
                else:
                    agged_WSI_embs_level = self.resampler_layer_gmm(agged_WSI_embs_level)
                if agg_level is None:
                    agg_level = agged_WSI_embs_level
                else:
                    agg_level += agged_WSI_embs_level
            agged_WSI_embs.append(agg_level)

        if self.hierachical_token:
            fusion_embs = self.get_fusion_embedding_hierarchy(input_ids, agged_WSI_embs)
        else:
            fusion_embs = self.get_fusion_embedding(input_ids, agged_WSI_embs)

        attention_mask = self.pad_attention_fusion(fusion_embs.size(1), text_attention_mask)
        labels = self.pad_label_fusion(fusion_embs.size(1), labels)

        outputs = self.llm(inputs_embeds=fusion_embs, attention_mask=attention_mask, labels=labels)

        weight = getattr(self, 'att_loss_weight', 1.0)
        outputs['loss'] = outputs['loss'] + float(weight) * total_att_loss

        return outputs