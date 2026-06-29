---
frameworks:
- Pytorch
license: CC-BY-NC-4.0
tasks:
- text-to-speech

#model-type:
##如 gpt、phi、llama、chatglm、baichuan 等
#- gpt

#domain:
##如 nlp、cv、audio、multi-modal
#- nlp

#language:
##语言代码列表 https://help.aliyun.com/document_detail/215387.html?spm=a2c4g.11186623.0.0.9f8d7467kni6Aa
#- cn 

#metrics:
##如 CIDEr、Blue、ROUGE 等
#- CIDEr

#tags:
##各种自定义，包括 pretrained、fine-tuned、instruction-tuned、RL-tuned 等训练方法和其他
#- pretrained

#tools:
##如 vllm、fastchat、llamacpp、AdaSeq 等
#- vllm
---
Download [F5-TTS_Emilia-ZH-EN](https://www.modelscope.cn/models/SWivid/F5-TTS_Emilia-ZH-EN/files) or [E2-TTS_Emilia-ZH-EN](https://www.modelscope.cn/models/SWivid/E2-TTS_Emilia-ZH-EN/files) and place under ckpts/
```
ckpts/
    F5TTS_v1_Base/
        model_1250000.safetensors
```
Github: https://github.com/SWivid/F5-TTS      
Paper: [F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching](https://arxiv.org/abs/2410.06885)
#### 模型文件和权重，可浏览“模型文件”页面获取。
#### 您可以通过如下git clone命令，或者ModelScope SDK来下载模型

SDK下载
```bash
pip install modelscope
```
```python
from modelscope import snapshot_download
model_dir = snapshot_download('F5-TTS_Emilia-ZH-EN')
```
Git下载
```
git clone https://www.modelscope.cn/SWivid/F5-TTS_Emilia-ZH-EN.git
```

<p style="color: lightgrey;">如果您是本模型的贡献者，我们邀请您根据<a href="https://modelscope.cn/docs/ModelScope%E6%A8%A1%E5%9E%8B%E6%8E%A5%E5%85%A5%E6%B5%81%E7%A8%8B%E6%A6%82%E8%A7%88" style="color: lightgrey; text-decoration: underline;">模型贡献文档</a>，及时完善模型卡片内容。</p>