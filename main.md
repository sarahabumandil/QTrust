::: IEEEkeywords
multimodal learning , emotion recognition , cross attention , modality
imbalance , audio visual fusion
:::

# Introduction

Inferring human emotion in real world settings rarely works when a
system relies on a single cue . Background noise can easily obscure
vocal prosody, while poor lighting or head movement can hide facial
expressions [@byeon]. Combining audio and vision helps, yet in sensor
rich platforms such as the Nabra project, adding more inputs does not
automatically guarantee better recognition.

In fact, standard joint training often degrades accuracy. On CREMAD,
jointly trained concatenation reaches only 58.83%, falling behind a
model trained on video alone (62.17%) [@arl]. When one stream converges
faster or carries cleaner features, it dominates gradient updates during
backpropagation and leaves the weaker encoder under trained.

Existing studies treat cross modal interaction and gradient balancing as
two separate problems. Cross-attention models let speech and visual
features attend to each other [@praveen; @byeon], but they do not
control how strongly each backbone updates. Conversely, imbalance-aware
methods regulate those gradient shares [@ogm; @arl; @pdmp], yet ARL
fixes its primary benchmark to simple concatenation [@arl]. This leaves
a direct architectural question : does token level bi directional cross
attention add value when trained jointly with ARL?

To answer this question , we build a controlled replacement for the
fusion head inside ARL , leaving full GPU execution as our immediate
next milestone. Our contributions are:

- We build a bi directional cross attention module over unpooled audio
  and visual tokens that fits into ARL without extra unimodal
  classifiers (Section [3](#sec:method){reference-type="ref"
  reference="sec:method"}) .

- We prove mathematically that attention between globally pooled vectors
  collapses into a basic linear projection , and we design an ablation
  setup to isolate this effect
  (Sections [3](#sec:method){reference-type="ref"
  reference="sec:method"} and [4](#sec:exp){reference-type="ref"
  reference="sec:exp"}) .

- We propose a six modality fairness taxonomy that separates deciding
  *which sensors enter a system* from *how active modalities are
  weighted during training*
  (Section [3](#sec:method){reference-type="ref"
  reference="sec:method"}) .

- We release a clean PyTorch codebase built on the ARL repository along
  with a three seed CREMA D evaluation protocol
  (Section [4](#sec:exp){reference-type="ref" reference="sec:exp"}) .

# Related Work

## Audio Visual Fusion and Cross Attention

Attention based fusion replaces fixed concatenation with feature
dependent interaction . Praveen *et al.* let each modality attend to a
joint audio visual representation for dimensional emotion
estimation [@praveen] . Byeon *et al.* pair bi directional cross
attention with a temporal convolutional network (TCN) , which stacks
causal convolutions over time [@tcn] , alongside a text guided
contrastive loss for expression recognition in the wild [@byeon] . Our
module adopts a similar bi directional design but skips temporal
modeling , since we sample only a single frame per clip .

## Modality Imbalance and Asymmetric Optimization

Imbalance aware training methods prevent joint optimization from wasting
useful unimodal signals . OGM GE [@ogm] , AGM [@agm] , and PMR [@pmr]
adjust gradients or feature representations to push modalities toward
equal learning . Grad Blending [@gblend] , MLA [@mla] ,
MMPareto [@mmpareto] , and D&R [@dr] rely on separate unimodal losses ,
alternating updates , or re learning stages . In contrast , ARL [@arl]
and PDMP [@pdmp] show that forcing equal weights is suboptimal : ARL
scales each modality's share inversely with its prediction variance ,
whereas PDMP favors whichever modality performs best on its own .

## Low Quality and Beyond Triad Learning

Studies extending beyond audio , vision , and text mostly examine noisy
data and missing inputs . Zhang *et al.* group low quality multimodal
fusion into noisy , incomplete , imbalanced , and quality varying
cases [@lowq] . Wu *et al.* review missing modality learning and cover
physiological , biosensor , and motion sensor streams [@missing] . Among
the studies we examine , however , imbalance aware optimizers have not
been tested on physiological or environmental signals [@arl; @pdmp] .

# Proposed Methodology {#sec:method}

## Conceptual Six Modality Fairness Framework

Fairness can fail before training even begins if an entire class of
signals is excluded from the system .
Table [1](#tab:tax){reference-type="ref" reference="tab:tax"} outlines
six modality classes alongside the primary quality risk we expect for
each , adopting the categories from [@lowq] . These entries represent
design hypotheses rather than empirical measurements . Since ARL relies
strictly on unimodal and fused logits , its weighting rule applies to
any backbone ; this supports an architecture independent criterion ,
though its performance outside audio and vision remains untested .

::: {#tab:tax}
  Modality class             Expected primary risk
  -------------------------- ---------------------------------------
  Language                   Noise , incompleteness
  Audio                      Noise , quality variation
  Vision                     Occlusion , quality variation
  Touch and motion           Incompleteness , sensor drift
  Physiological indicators   Noise , subject variation , imbalance
  Environmental sensors      Weak task relevance , imbalance

  : Conceptual taxonomy (hypotheses , not evaluated)
:::

## Encoders and Bi Directional Cross Attention

Effective cross modal interaction requires multiple spatial or temporal
positions to attend across . Two separate ResNet 18 backbones [@resnet]
extract an audio feature map and a visual feature map , which we flatten
into token sequences $Z_a\in\mathbb{R}^{N_a\times d}$ and
$Z_v\in\mathbb{R}^{N_v\times d}$ with embedding dimension $d=512$ .
Given the input resolutions specified in
Section [4](#sec:exp){reference-type="ref" reference="sec:exp"} , the
audio sequence spans $N_a=54$ time frequency positions while the visual
sequence covers $N_v=49$ spatial grid locations from a single frame .
Fig. [1](#fig:arch){reference-type="ref" reference="fig:arch"}
illustrates the full network layout .

<figure id="fig:arch" data-latex-placement="t">

<figcaption>Proposed architecture . Solid : fused path . Dashed :
unimodal paths that bypass cross attention and share <span
class="math inline">LN</span> and <span
class="math inline">(<em>W</em>, <em>b</em>)</span> with it . Dotted :
ARL gradient scaling of each encoder . The residual , <span
class="math inline">LN</span> , and pooling steps implement (1) and (2)
.</figcaption>
</figure>

Each stream queries the other through multi head
attention [@transformer] with 8 heads and a dropout rate of 0.1 :
$$\begin{align}
\tilde Z_a &= \mathrm{LN}_a\big(Z_a+\mathrm{MHA}_{a\leftarrow v}(Z_a,Z_v,Z_v)\big) ,\\
\tilde Z_v &= \mathrm{LN}_v\big(Z_v+\mathrm{MHA}_{v\leftarrow a}(Z_v,Z_a,Z_a)\big) ,
\end{align}$$ where LN denotes layer normalization and the residual
connection preserves each stream's original features . Applying mean
pooling yields $\tilde z_a$ and $\tilde z_v$ , and the fused logits are
computed as $p^f=W[\tilde z_a;\tilde z_v]+b$ .

Operating over unpooled tokens allows the attention layer to weight
specific positions in the opposite modality , whereas pooled attention
loses this selectivity .

**Proposition (pooled degeneracy) .** If $N_a=N_v=1$ and attention
dropout is turned off , each cross attention output becomes an affine
function of the other modality and stays independent of the query .

*Proof :* For head $h$ , the softmax normalizes over a single key , so
its weight equals $\exp(s_h)/\exp(s_h)=1$ regardless of the score $s_h$
. Each head therefore outputs only the value projection
$W^V_h z_v+b^V_h$ . Concatenating all heads and applying the output
projection gives $Pz_v+c$ , which leads to
$\tilde z_a=\mathrm{LN}_a(z_a+Pz_v+c)$ . The reverse direction
$v\leftarrow a$ follows identically .$\blacksquare$

During training , dropout on the attention weights (rate 0.1) randomly
drops or rescales each head's unit weight , still without depending on
the query . We keep this pooled variant in our ablation protocol and do
not treat it as true selective attention .

**Unimodal paths .** ARL requires logits that rely strictly on a single
modality . Zeroing one input before the fusion block fails because the
zeroed stream still attends to the active stream . Instead , we bypass
the attention block completely and pad the inactive half of the
classifier input with zeros : $$\begin{align}
p^{m_0}&=W[\,\overline{\mathrm{LN}_a(Z_a)};\mathbf{0}\,]+b , &
p^{m_1}&=W[\,\mathbf{0};\overline{\mathrm{LN}_v(Z_v)}\,]+b ,
\end{align}$$ where the overbar indicates averaging across tokens ,
$m_0$ represents audio , and $m_1$ represents vision .

## Variance Aware Asymmetric Optimization

ARL scales each modality's training contribution inversely with its
prediction variance [@arl] . Using the self information entropy of the
softmax output to approximate variance , the inverse variance score for
modality $m$ is written as $$\begin{equation}
q^{m}=1\Big/\Big(-\sum_{j=1}^{C}\sigma(p^{m})_j\log\sigma(p^{m})_j\Big) ,
\end{equation}$$ where $C$ is the class count and $\sigma$ denotes
softmax .

Given the current optimization dependency $d^{m}$ for modality $m$ , the
gradient modulation weights are computed using a temperature parameter
$T$ : $$\begin{equation}
[a^{m_0},a^{m_1}]=\sigma\big([\,T q^{m_0}d^{m_1},\;T q^{m_1}d^{m_0}\,]\big) .
\end{equation}$$ Following the public ARL codebase , we average
entropies across each mini batch , normalize them with a lower bound of
0.3 , and estimate $d^m$ from the normalized mean absolute logits . Each
backbone gradient $g$ is then rescaled to $g(1+a^{m})$ , where the unit
residual keeps weaker encoders from stalling . Training minimizes the
combined cross entropy and unimodal regularization loss :
$$\begin{equation}
L_{ARL}=L_{CE}(p^f,y)+\gamma\,[L_{CE}(p^{m_0},y)+L_{CE}(p^{m_1},y)] .
\end{equation}$$

Because both unimodal branches reuse the shared linear head and layer
normalization weights , integrating ARL introduces zero extra parameters
outside the fusion layer .
Algorithm [\[alg:train\]](#alg:train){reference-type="ref"
reference="alg:train"} outlines the full training loop .

:::: algorithm
::: algorithmic
$a^{m_0}\leftarrow a^{m_1}\leftarrow 0.5$ Encode $Z_a,Z_v$ ; if $e>e_w$
, attach gradient scaling $1+a^{m}$ Compute $p^f$ via cross attention ,
and $p^{m_0},p^{m_1}$ without it $\gamma_e\leftarrow\gamma$ if $e>e_w$ ,
else $1$ $L\leftarrow L_{CE}(p^f,y)+\gamma_e\sum_m L_{CE}(p^m,y)$
Backpropagate , clip the gradient norm , and update weights Update
$a^{m_0},a^{m_1}$ from logits (used in the next step)
:::
::::

# Experimental Protocol {#sec:exp}

## Dataset and Implementation Details

CREMA D consists of 7,442 acted audio visual clips labeled across six
emotion categories [@cremad] ; we adopt the exact partition from the ARL
repository with 6,698 training clips and 744 test clips . Each audio
track is resampled to 22.05 kHz , padded or trimmed to 3 s , and
transformed into a $257\times188$ log magnitude spectrogram . A single
frame sampled at random from each video clip during both training and
evaluation is resized or cropped to $224\times224$ . We train both
ResNet 18 encoders from scratch using SGD (learning rate $10^{-3}$ ,
momentum 0.9 , weight decay $10^{-4}$ , batch size 64) over 100 epochs ,
dropping the learning rate by a factor of 10 at epoch 70 . For ARL
optimization , we set $\gamma=4$ , $T=8$ , and warm up length $e_w=5$ .

To prevent tuning models directly on test samples , we report final
epoch accuracy and macro F1 averaged across seeds 0 , 1 , and 2
alongside their standard deviation . Because this partition lacks a
separate validation split , peak epoch scores are reported strictly for
reference against earlier studies and remain optimistic . Evaluation
covers all 744 test clips . Since all 91 actors appear across both
training and test splits , these numbers reflect speaker dependent
recognition . Our codebase has cleared CPU smoke tests using synthetic
tensors but awaits full GPU training on CREMA D .

## Main Comparison

Table [2](#tab:main){reference-type="ref" reference="tab:main"}
summarizes published reference benchmarks alongside placeholder rows for
our planned experiments . Baseline figures are taken directly
from [@arl] without re execution ; because their checkpoint selection
rules and spectrogram dimensions (listed as $257\times299$) may vary ,
only our own rows will serve as a strictly controlled comparison once
executed .

::: {#tab:main}
+------------------------+--------------------+------------------------+
| Method                 | Acc (%) $\uparrow$ | Macro F1 (%)           |
|                        |                    | $\uparrow$             |
+:=======================+:==================:+:======================:+
| *Published in [@arl]*                                                |
+------------------------+--------------------+------------------------+
| Audio only             | 57.27              | 57.89                  |
+------------------------+--------------------+------------------------+
| Visual only            | 62.17              | 62.78                  |
+------------------------+--------------------+------------------------+
| Concatenation          | 58.83              | 59.43                  |
+------------------------+--------------------+------------------------+
| OGM GE                 | 64.34              | 64.93                  |
+------------------------+--------------------+------------------------+
| PMR                    | 65.12              | 65.91                  |
+------------------------+--------------------+------------------------+
| MMPareto               | 70.19              | 70.82                  |
+------------------------+--------------------+------------------------+
| MLA                    | 73.21              | 73.77                  |
+------------------------+--------------------+------------------------+
| D&R                    | 73.52              | 73.96                  |
+------------------------+--------------------+------------------------+
| ARL (concat)           | 76.61              | 77.14                  |
+------------------------+--------------------+------------------------+
| *Our runs , final epoch (pending GPU execution)*                     |
+------------------------+--------------------+------------------------+
| ARL (concat)           | *Scheduled*        | *Scheduled*            |
+------------------------+--------------------+------------------------+
| Ours (cross            | *Scheduled*        | *Scheduled*            |
| attention + ARL)       |                    |                        |
+------------------------+--------------------+------------------------+

: Comparison on CREMA D
:::

## Ablation Study

Table [3](#tab:abl){reference-type="ref" reference="tab:abl"} isolates
the impact of the fusion head from that of ARL optimization . The top
two rows optimize solely the fused cross entropy loss , whereas the
bottom three rows introduce asymmetric gradient scaling and unimodal
regularization . Including the pooled row verifies whether performance
shifts require spatial temporal token selection or simply stem from the
added cross modal projection .

::: {#tab:abl}
+:----------------+:-----------:+:-----------:+:-----------:+:-----------:+
|                 | Final epoch               | Best epoch                |
+-----------------+-------------+-------------+-------------+-------------+
| Configuration   | Acc         | F1          | Acc         | F1          |
|                 | $\uparrow$  | $\uparrow$  | $\uparrow$  | $\uparrow$  |
+-----------------+-------------+-------------+-------------+-------------+
| Concatenation   | *Scheduled* | *Scheduled* | *Scheduled* | *Scheduled* |
+-----------------+-------------+-------------+-------------+-------------+
| \+ Token cross  | *Scheduled* | *Scheduled* | *Scheduled* | *Scheduled* |
| attention       |             |             |             |             |
+-----------------+-------------+-------------+-------------+-------------+
| Concatenation + | *Scheduled* | *Scheduled* | *Scheduled* | *Scheduled* |
| ARL             |             |             |             |             |
+-----------------+-------------+-------------+-------------+-------------+
| Pooled cross    | *Scheduled* | *Scheduled* | *Scheduled* | *Scheduled* |
| attention + ARL |             |             |             |             |
+-----------------+-------------+-------------+-------------+-------------+
| Token cross     | *Scheduled* | *Scheduled* | *Scheduled* | *Scheduled* |
| attention + ARL |             |             |             |             |
+-----------------+-------------+-------------+-------------+-------------+

: Ablation protocol on CREMA D (runs pending)
:::

Every row contrast isolates one architectural decision . Comparing
rows 1 and 2 contrasts plain concatenation against token level cross
attention under standard cross entropy , capturing the full effect of
the module including its extra parameters and layer normalization .
Rows 3 through 5 repeat this comparison under ARL . Contrasting row 3
against row 4 measures the impact of inserting the degenerate cross
modal projection with normalization . Contrasting row 4 against row 5
holds the module architecture and parameter count constant while
switching inputs from pooled vectors to unpooled tokens , isolating
query dependent selection across time frequency and spatial locations .
Finally , comparing row 1 with row 3 and row 2 with row 5 reveals the
gain brought by ARL under each fusion mechanism .

# Conclusion and Limitations

We integrated bi directional cross attention inside ARL , proved
mathematically why pooled vector attention collapses into a linear map ,
and built leak free unimodal paths . Because this paper presents no
trained checkpoints for our proposed architecture , whether spatial
temporal cross attention outperforms plain concatenation remains an open
empirical question . Our planned benchmark covers two modalities , a
single acted emotion dataset with a speaker dependent split , one frame
per video clip , and three random seeds . Running these experiments on
GPU is our immediate next step . Finally , the six modality taxonomy
serves as a conceptual guide , and testing it on live physiological and
environmental streams inside the Nabra platform remains future work .

::: thebibliography
99 H. Cao, D. G. Cooper, M. K. Keutmann, R. C. Gur, A. Nenkova, and R.
Verma, "CREMA-D: Crowd-sourced emotional multimodal actors dataset,"
*IEEE Trans. Affective Comput.*, vol. 5, no. 4, pp. 377--390, 2014. S.
Wei, C. Luo, and Y. Luo, "Improving multimodal learning via imbalanced
learning," in *Proc. ICCV*, 2025, arXiv:2507.10203. S. Wei, C. Luo, Q.
Zhu, and Y. Luo, "PDMP: Rethinking balanced multimodal learning via
performance-dominant modality prioritization," arXiv:2604.05773, 2026.
R. G. Praveen *et al.*, "A joint cross-attention model for audio-visual
fusion in dimensional emotion recognition," arXiv:2203.14779, 2022. J.
Byeon, J. Kim, and S. Lim, "Multimodal emotion recognition via
bi-directional cross-attention and temporal modeling," arXiv:2603.11971,
2026. S. Bai, J. Z. Kolter, and V. Koltun, "An empirical evaluation of
generic convolutional and recurrent networks for sequence modeling,"
arXiv:1803.01271, 2018. X. Peng, Y. Wei, A. Deng, D. Wang, and D. Hu,
"Balanced multimodal learning via on-the-fly gradient modulation," in
*Proc. CVPR*, 2022, pp. 8238--8247. H. Li, X. Li, P. Hu, Y. Lei, C. Li,
and Y. Zhou, "Boosting multi-modal model performance with adaptive
gradient modulation," in *Proc. ICCV*, 2023, pp. 22214--22224. Y. Fan,
W. Xu, H. Wang, J. Wang, and S. Guo, "PMR: Prototypical modal rebalance
for multimodal learning," in *Proc. CVPR*, 2023, pp. 20029--20038. W.
Wang, D. Tran, and M. Feiszli, "What makes training multi-modal
classification networks hard?" in *Proc. CVPR*, 2020, pp. 12695--12705.
X. Zhang, J. Yoon, M. Bansal, and H. Yao, "Multimodal representation
learning by alternating unimodal adaptation," arXiv:2311.10707, 2023. Y.
Wei and D. Hu, "MMPareto: Boosting multimodal learning with innocent
unimodal assistance," arXiv:2405.17730, 2024. Y. Wei, S. Li, R. Feng,
and D. Hu, "Diagnosing and re-learning for balanced multimodal
learning," in *Proc. ECCV*, 2024, pp. 71--86. Q. Zhang *et al.*,
"Multimodal fusion on low-quality data: A comprehensive survey,"
arXiv:2404.18947, 2024. R. Wu, H. Wang, H.-T. Chen, and G. Carneiro,
"Deep multimodal learning with missing modality: A survey," *Trans.
Mach. Learn. Res.*, 2026. K. He, X. Zhang, S. Ren, and J. Sun, "Deep
residual learning for image recognition," in *Proc. CVPR*, 2016, pp.
770--778. A. Vaswani *et al.*, "Attention is all you need," in *Proc.
NeurIPS*, 2017.
:::

# Authors {#authors .unnumbered}

::: minipage
[image]{.image .placeholder original-image-src="photos/sarah"
original-image-title="" width="\\linewidth"}
:::

::: minipage
**Sarah Ahmed Aboumandíle**\
University College of Applied Sciences (UCAS), Gaza, Palestine.
:::

::: minipage
[image]{.image .placeholder original-image-src="photos/asala"
original-image-title="" width="\\linewidth"}
:::

::: minipage
**Asala Abu Gharara**\
University College of Applied Sciences (UCAS), Gaza, Palestine.
:::

::: minipage
[image]{.image .placeholder original-image-src="photos/mahmoud"
original-image-title="" width="\\linewidth"}
:::

::: minipage
**Mahmoud Mansour Abdo**\
Dept. of Electrical Technology, Assiut International Technological
University (AITU), Egypt.
:::

::: minipage
[image]{.image .placeholder original-image-src="photos/medhat"
original-image-title="" width="\\linewidth"}
:::

::: minipage
**Medhat Attia**\
School of Computing and Engineering, University of West London, United
Kingdom.
:::
