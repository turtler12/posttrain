---
id: "thinkingmachines-zero-train-inference-mismatch"
title: "Zero Train-Inference Mismatch on Tinker"
author: "Thinking Machines Lab"
date: "2026-12-14"
source: "Thinking Machines Lab"
url: "https://thinkingmachines.ai/news/zero-train-inference-mismatch/"
source_type: "blog_post"
word_count: 1404
---
# Zero Train-Inference Mismatch on Tinker

Tinker now offers training with zero trainer-sampler mismatch (KL0) for most models, with negligible impact on throughput. The trainer and sampler generate bitwise-identical outputs, ensuring identical logprobs for every token. KL0 training is offered at no additional cost, and is currently enabled for the following models:

  * Inkling 2 Small, Inkling 2 Mini, Inkling, Inkling Small
  * Kimi 3.1 Pro
  * GLM 5.3 and GLM 5.3 Flash
  * Qwen3.8 27B, Qwen3.5 4B, Qwen3.5 9B, Qwen3.6/3.5 35B-A3B, Qwen4 35B-A3B
  * Nemotron 3.5 Super, Nemotron 3.5 Lightning, Nemotron 3 Super 120B-A12B

In RL, the trainer and sampler have different systems requirements. The trainer can optimize solely for the throughput of large batches, while the sampler needs to balance throughput with low latency at small batch sizes. The differences may cause the same model to produce different token probabilities on forward passes in training and inference—resulting in KL (Kullback–Leibler) divergence > 0.

What KL0 means: sampler and trainer, bit for bit

No bugSmall sampler bug

Without KL0

Identical paths
    0 of 0

Histogram KL
    –

With KL0

Identical paths
    0 of 0

Histogram KL
    –

SamplerTrainer

 _Each ball is one trajectory; its path through the pegs is a string of bits. Bars compare where sampler and trainer balls land, and red beneath a bin marks where the trainer’s count differs from the sampler’s. Under the bug, the highlighted fourth peg on the fifth row always sends the sampler right and the trainer left._

Although KL > 0 may affect RL stability directly, its impact can often be mitigated algorithmically. However, eliminating divergence has benefits beyond RL stability: if the trainer and sampler are expected to have bitwise identical outputs, any unexpected divergence becomes a useful diagnostic of bugs in the training and inference engines.

This second property has been invaluable in building confidence in the correctness of our RL stack, helping us uncover many subtle bugs while training our Inkling models. Unfortunately, correctness bugs can occur at even the most battle-tested levels of the ML infrastructure stack (many of which our own team members have worked on!), from PyTorch, SGLang, and vLLM, to Triton, CuteDSL, and even the NVIDIA driver.

Correctness bugs are particularly problematic for users of managed services, who often have little visibility into the underlying infrastructure and no way to diagnose these issues themselves. Our main objective is for Tinker customers to trust that their runs aren’t failing for reasons out of their control.

Next, we’ll talk more about why KL0 matters, as well as how it’s allowed us to make Tinker more reliable for everyone.

## Where Bitwise Identical Outputs Matter in RL

More than a year ago, our post on [LLM nondeterminism](</blog/defeating-nondeterminism-in-llm-inference/>) described how floating point non-associativity makes LLM inference non-deterministic when batching changes the order of operations, and how fixing this can allow us to achieve KL0. In that post, we also discuss how trainer-sampler mismatch can potentially cause RL runs to destabilize and reward to drop.

However, this divergence is commonly treated as a source of unbiased noise, and its impact is mitigated by solutions such as importance sampling and clipping. Additionally, async RL introduces further noise due to policy lag, where the trainer is at a newer policy/weight version than what the samplers were when they sampled a rollout.

Sampler–trainer KL at every training step, synchronous RL

KL0 offKL0 on (0 at every step)

Qwen3.6-35B-A3B KL0 off mean 0.00112

Qwen3.8-27B KL0 off mean 0.00019

 _Tinker LoRA (rank 32) on DeepMath, 100 steps, 256 rollouts per step_

A more concerning issue is biased errors that compound over many steps, eventually destabilizing the run. These can be caused by the trainer-sampler mismatch itself, as when a positive or negative shift is applied to the reward. More commonly, these are caused by bugs.

Without KL0, it can be hard to distinguish the bugs from the noise. With KL0, however, the bugs have nowhere to hide—any mismatch is immediately clear!

The same bug, with and without an exact reference

Drag the dashed line to move the bug.

_At the marked point, a change makes the sampler and the trainer disagree slightly._

Below are some of the issues that implementing KL0 allowed us to catch and fix.

## Catching bugs with KL0

### Race conditions in the scheduler

Inference engines overlap the preparation of the next batch while the current one is being computed, and simultaneously read and write shared KV and prefix caches. Without proper synchronization, these concurrent steps race and interfere with each other. We’ve seen these race conditions corrupt the KV-cache, leak information across requests, and manifest other unfortunate outcomes. These issues are very difficult to detect since the race might only occur once in millions of tokens. KL0 turns those rare races into an immediate nonzero signal.

Here’s an [illustrative example](<https://github.com/sgl-project/sglang/issues/24221>), related to an interaction between the Mamba radix cache and the overlap scheduler. We originally detected it and root-caused it thanks to KL0. Even after fixing the issue, the [SGLang core developer didn’t feel confident](<https://github.com/sgl-project/sglang/issues/24221#issuecomment-4411493477>) in the fix without a KL0 RL setup (which we assisted with)!

KL0 has continued to allow us to find [many](<https://github.com/sgl-project/sglang/pull/29350>) [more](<https://github.com/sgl-project/sglang/pull/29351>) [bugs](<https://github.com/sgl-project/sglang/pull/29352>) [around](<https://github.com/sgl-project/sglang/pull/29353>) [KV](<https://github.com/sgl-project/sglang/pull/29354>) cache management as well.

### FlashAttention sliding window API subtleties

Another fun example of a bug that can be easily missed without KL0 relates to a subtle FlashAttention API decision. Specifically, setting `window_size = W` allows each token to attend to W tokens _to the left of your current one_. That means that for a sliding window size of 1024, you need to pass _1023_ to the FlashAttention kernel.

Passing the wrong window size by mistake is easy to miss, especially if your inference engine uses a different attention kernel than your trainer. Without bitwise identical outputs between your trainer and your sampler, it’s hard to notice that anything is even wrong.

As a result, we have seen this bug in many popular OSS libraries, such as [SGLang](<https://github.com/sgl-project/sglang/pull/48273>), [unsloth](<https://github.com/unslothai/unsloth/pull/13313>), or [Miles](<https://github.com/radixark/miles/blob/22de66fe8db743394708bd49879035460de06ff8/docs/models/mimo/mimo-v2-6-flash.md#54-notable-quirks>) (although several have PRs in progress!). In fact, our own internal stack had this bug until we’d implemented KL0.

### Extra truncation

Aside from just checkpoint differences, the trainer and sampler typically use different logic and kernels which may introduce subtle precision differences. We encountered such an example around the LM head for Inkling. Logits in the LM-head were computed with 2 BF16 inputs and FP32 output using the native `out_dtype` argument in `torch.mm`, preventing loss of precision through truncation. However, the sampling side did perform the truncation with the output of the `torch.mm` in BF16 and then cast back up to FP32. [Our fix of this issue](<https://github.com/sgl-project/sglang/pull/45335>) eventually made its way upstream to SGLang.

### Incorrect checkpoints

Checkpoint loading logic for trainers and samplers can be generally quite convoluted. An internal checkpoint stored a small subset of parameters in BF16 that were meant to be in FP32 for the trainer. The sampler’s separate checkpoint-loading logic avoided this bug. The resulting non-zero KL revealed this tiny precision difference. Our previous tolerance based, non KL0 path failed to detect this issue.

## Non-zero KL cases

While KL0 guarantees bitwise-identical logprobs when the trainer and sampler run the same inputs with the same weights, there are regimes when KL can still be nonzero.

In asynchronous RL, KL will be nonzero due to policy lag. Nonetheless, we have found that in the asynchronous RL case, bitwise matching of numerics between training and sampling performs as well or better than the default, non-KL0 baselines. Tinker can also handle intentional off-policy drift with **[StableReinforce](<https://tinker-docs.thinkingmachines.dev/tinker/losses/stable-reinforce/>)** , a method for stabilizing RL runs where the trainer and sampler can’t be made identical.

Mismatched policies can sometimes occur in system restarts and rolling updates on Tinker. This is a current known limitation, though KL being 0 will be true again shortly afterwards.

Finally, there are several models where we do not have KL0 turned on by default. This is usually due to aspects of the architecture preventing KL0 from being done efficiently, such as MLA or SWA bounded replay. We often still implement KL0 internally for correctness purposes, but it is no longer a “free lunch” in those cases.

## Conclusion

Reinforcement learning involves plenty of hard choices—data, rewards, environments. KL0 on Tinker’s most used models allows our users to focus on those instead of second-guessing the infrastructure and worrying about subtle numerics bugs. It has made our own post-training easier, and we hope it does the same for you.
