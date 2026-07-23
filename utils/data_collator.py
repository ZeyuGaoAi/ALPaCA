import os
import re
import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from collections.abc import Mapping

import numpy as np
import torch
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.data.data_collator import pad_without_fast_tokenizer_warning, _torch_collate_batch


class DataCollatorMixin:
    def __call__(self, features, return_tensors=None):
        if return_tensors is None:
            return_tensors = self.return_tensors
        if return_tensors == "tf":
            return self.tf_call(features)
        elif return_tensors == "pt":
            return self.torch_call(features)
        elif return_tensors == "np":
            return self.numpy_call(features)
        else:
            raise ValueError(f"Framework '{return_tensors}' not recognized!")


@dataclass
class MyDataCollatorForWPathVLM(DataCollatorMixin):
    tokenizer: PreTrainedTokenizerBase
    fea_root: str = None
    agg_strategy: str = 'longnet,gmm'
    which_data: str = 'public'
    n_heads: List[int] = field(default_factory=lambda: [32, 16, 8])
    fea_name_list: List[str] = field(default_factory=lambda: ['f1024', 'f2048', 'f4096'])
    fea_dim: int = 512
    n_level: int = 3
    mlm: bool = False
    mlm_probability: float = 0.15
    pad_to_multiple_of: Optional[int] = None
    tf_experimental_compile: bool = False
    return_tensors: str = "pt"
    test: bool = False

    def __post_init__(self): 
        if self.mlm and self.tokenizer.mask_token is None:
            raise ValueError(
                "This tokenizer does not have a mask token which is necessary for masked language modeling. "
                "You should pass `mlm=False` to train on causal language modeling instead."
            )
        self.question_token_id = self.tokenizer.convert_tokens_to_ids('<|Question|>')
        self.answer_token_id = self.tokenizer.convert_tokens_to_ids('<|Answer|>')
        self.pad_token_id = self.tokenizer.pad_token_id
        self.agg_strategy = self.agg_strategy.split(",")
        self.fea_root = self.fea_root.split(",")
    
    def __feature_trans__(self, examples: List[Union[List[int], Any, Dict[str, Any]]], key: str, cor: str, agg_strategy):
        
        fea_list = []
        cor_list = []
        patch_masks = []
        max_dim = 0
        
        for d in examples:
            current_dim = d[key].shape[0]
            if current_dim > max_dim:
                max_dim = current_dim

        for d in examples:
            original_data = d[key]
            original_cor = d[cor]
            current_dim =  d[key].shape[0]
            if agg_strategy=="gmm":
                padded_data = np.zeros([max_dim, self.fea_dim*2+1])
            else:
                padded_data = np.zeros([max_dim, self.fea_dim])
            cor_data = np.zeros([max_dim, 2], dtype=int)
            patch_mask = np.zeros(max_dim, dtype=int)

            padded_data[:current_dim, :] = original_data
            patch_mask[:int(current_dim)] = 1
            cor_data[:int(current_dim), :] = original_cor
            

            fea_list.append(torch.from_numpy(padded_data).to(torch.float32))
            cor_list.append(torch.from_numpy(cor_data))
            patch_masks.append(patch_mask)
        
        return fea_list, cor_list, patch_masks

    def __load_full_feature__(self, fea_path_ori: str, fea_root: str):

        if self.which_data == 'public':
            fea_path = '/'.join(fea_path_ori.split('/')[-2:])
        else:
            fea_path = fea_path_ori.split('/')[-1]

        fea_path = os.path.join(fea_root, fea_path)
        fea = np.load(fea_path, allow_pickle=True)
        f = fea[()]['feature']
        cor = fea[()]['index']

        if f.shape[0] > 15000:
            f = f[:15000, :]
            cor = cor[:15000]

        cor = np.array([filename.split('_')[:2] for filename in cor], dtype=int)

        return f, cor

    def __load_clusters_feature__(self, fea_path_ori: str, fea_root: str):

        if self.which_data == 'public':
            fea_path = '/'.join(fea_path_ori.split('/')[-2:])
        else:
            fea_path = fea_path_ori.split('/')[-1]
        # fea_path = fea_path.split('_')[0] + '.npy'
        fea_path = re.sub(r'(?:_[^_]+){2}\.npy$', '.npy', fea_path)
        # fea_path = fea_path.split('.')[0] + '.npy'
        # if "gmm" in self.agg_strategy:
        #     fea_path = os.path.join(self.gmm_root, fea_path)
        # else:
        fea_path = os.path.join(fea_root, fea_path)
        fea = np.load(fea_path, allow_pickle=True)
        f1 = fea[()]['f1024']
        f2 = fea[()]['f2048']
        f3 = fea[()]['f4096']
        cor1 = np.zeros((f1.shape[0], 2), dtype=int)
        cor2 = np.zeros((f2.shape[0], 2), dtype=int)
        cor3 = np.zeros((f3.shape[0], 2), dtype=int)

        return [f1, f2, f3], [cor1, cor2, cor3]

    def torch_call(self, examples: List[Union[List[int], Any, Dict[str, Any]]]) -> Dict[str, Any]:
        # agg_strategys = self.agg_strategy.split(",")
        merged_batch = {}
        examples_copy = copy.deepcopy(examples)
        for i in range(len(self.agg_strategy)):
            fea_root = self.fea_root[i]
            agg_strategy = self.agg_strategy[i]
            fea_list = []
            cor_list = []
            patch_mask_list = []
            exa_list = []
            instructs = []
            if len(examples[0].keys())<len(examples_copy[0].keys()):
                examples = examples_copy

            if self.test:
                ans_list = []
                qes_list = []
                slide_id_list = []
                for d in examples:
                    qes_list.append(d["question"])
                    ans_list.append(d["answer"])
                    slide_id_list.append(d["slide_id"])
                    del d["question"],d["answer"],d["slide_id"]
            
            # load img embeddings from local npy
            for d in examples:
                exa = {}

                for i in range(len(self.fea_name_list)):
                    fea_name = self.fea_name_list[i]
                    fea_path_ori = d[fea_name]
                    del d[fea_name]
                    if agg_strategy in ('longnet', 'abmil', 'random'):
                        f, cor = self.__load_full_feature__(fea_path_ori, fea_root)
                        exa['f{}'.format(i)] = f
                        exa['cor{}'.format(i)] = cor

                if agg_strategy in ('gmm', 'kmeans'):
                    f, cor = self.__load_clusters_feature__(fea_path_ori, fea_root)
                    for i in range(len(f)):
                        exa['f{}'.format(i)] = f[i]
                        exa['cor{}'.format(i)] = cor[i]

                exa_list.append(exa)

            # transfer to list
            for level in range(self.n_level):
                fea, cor, patch_mask = self.__feature_trans__(exa_list, "f{}".format(level), "cor{}".format(level),agg_strategy)
                fea_list.append(fea)
                cor_list.append(cor)
                patch_mask_list.append(patch_mask)

            # for instruct ids and mask padding
            if "input_ids_instruct" in examples[0].keys():
                for d in examples:
                    instruct = {}
                    instruct["input_ids"] = d["input_ids_instruct"]
                    instruct["attention_mask"] = d["attention_mask_instruct"]
                    instructs.append(instruct)
                    del d["input_ids_instruct"],d["attention_mask_instruct"]
            
                instruct_batch = pad_without_fast_tokenizer_warning(
                    self.tokenizer, instructs, return_tensors="pt", pad_to_multiple_of=self.pad_to_multiple_of
                )

            if isinstance(examples[0], Mapping):
                batch = pad_without_fast_tokenizer_warning(
                    self.tokenizer, examples, return_tensors="pt", pad_to_multiple_of=self.pad_to_multiple_of
                )
            else:
                batch = {
                    "input_ids": _torch_collate_batch(examples, self.tokenizer, pad_to_multiple_of=self.pad_to_multiple_of)
                }

            # If special token mask has been preprocessed, pop it from the dict.
            labels = batch["input_ids"].clone()

            # print(batch["input_ids"])
            # print(batch["attention_mask"])

            # print("####pre:")
            # print(labels)

            # process labels -> -100
            labels[labels == 128000] = -100
            labels[labels == self.pad_token_id] = -100

            for row in labels:
                # # 处理 pad_token_id
                # positions = (row == self.pad_token_id).nonzero(as_tuple=True)[0]
                # if len(positions) > 1:
                #     row[positions[1:]] = -100  # 保留第一个 pad_token_id，其他设置为 -100

                # 处理 question_token_id 和 answer_token_id
                start_idx = (row == self.question_token_id).nonzero(as_tuple=True)[0]
                end_idx = (row == self.answer_token_id).nonzero(as_tuple=True)[0]

                # 确保 start_idx 和 end_idx 不为空且为单一整数
                if len(start_idx) > 0 and len(end_idx) > 0:
                    start_idx = start_idx[0].item()  # 获取第一个匹配的索引并转换为整数
                    end_idx = end_idx[0].item()      # 获取第一个匹配的索引并转换为整数

                    if start_idx <= end_idx:
                        row[start_idx : end_idx + 1] = -100  # 将范围内的值设为 -100
            
            batch["labels"] = labels
            if instructs:
                batch["input_ids_instruct"] = instruct_batch["input_ids"][:,1:]
                batch["attention_mask_instruct"] = instruct_batch["attention_mask"][:,1:]

            if self.test:
                batch["answers"] = ans_list
                batch["questions"] = qes_list
                batch["slide_ids"] = slide_id_list

            for level in range(self.n_level):
                batch["fea{}".format(level)] = torch.stack(fea_list[level])
                # print('batch["fea{}".format(level)]', batch["fea{}".format(level)].dtype)
                batch["mask{}".format(level)] = torch.from_numpy(np.array(patch_mask_list[level], dtype=int))
                batch["cor{}".format(level)] = torch.stack(cor_list[level])
            merged_batch[agg_strategy] = batch
        return merged_batch

