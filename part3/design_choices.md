# Group 37 assignment 3 design choices and answers
## Questions and answers
1. Framing the task as a 0-shot and few-shot prompting:
    * What LLM are you using and why?

    *Qwen2.5-0.5B-Instruct, because we didn't have access to Snellius until late in the week and had to run things locally. Also, using an insturction-tuned model is better for our task. This helps explain why parsing the result did not fail.*

    * How do you frame classification as prompting? Do you prompt the model to generate the label or did you formulate classification as multiple-choice question, or else?

    *We framed it as a multiple-choice question with letter labels, answered by the model's generated text. A regex takes the first A B or C and inteprets it as correpsonding to entailment, neutral, or contradiction classification.*

    * Does the instruction affect classification performance? 

    *We did not direclty test different instruction formats and took the course's instruction template as inspiration.*

    * Do the number, order or particular choice of the examples/demonstrations affect classification performance?

    *Yes, in fact it turned out that our results gave the opposite of what we expected. 3-shot and 6-shot prompting performed considerably worse than 0-shot prompting, even when taking into account experimental variance. However, this test was done only on small subsets of the validation sets of each fold for computational reasons. Interestingly, neutral recall effectively never happened except for in the 6-shot case, but overall accuracy and F1 was still dominated by 0-shot within a full SD margin.*

    * Do sampling parameters used in generation affect classification performance?

    *We did not directly test this. We used greedy decoding and did not experiment direclty with temperature for computational reasons. However, we expect that sampling at a higher temperature would not have improved our results unless we combined it with majority vote or some other decision method.*

    * These are some hyperparameters that need to be considered when employing an LLM for the task. You could even consider to extend your experiments to a different family of LLMs, and see whether they perform better (however, be considerate of the resources available to you; stick to a model of a similar size in terms of model parameters). 

    *Is this a question?*
    
2. Fine tuning:
    * What approach did you use and why? Can you sketch, briefly and intuitively, how this technique makes the fine tuning problem more computationally approachable with the resources you have access to?

    *We used LoRA becuase it is a reliable standard and it makes the problem computationally tractable. Since LoRA learns a low-rank update as a product of two rectangular matricies. With the parameters we used, $r = 8$ and $\alpha = 16$, we only needed to train the equivalent of about 0.2% of the model's parameter count.*

    * What hyperparameters did you investigate and why? What impacts did you observe in resource consumption? What were the effects in classification performance? What tradeoffs did you settle for and why?

    *We did not directly test hyperparameters due to computational constraints. We used the default LoRA settings from the course material.*

3. Comparisons:
    * How do the different LLM-based approaches compare? How are you keeping an eye on experimental uncertainty? 

    *Our LoRA fine-tuning is clearly the best LLM approach. It reached 83.5% accuracy against 62.0% for zero-shot, a gain of 21.5 points. Few-shot prompting is worse than zero-shot and much less stable, because results swing by about 4.5 points depending on which demonstrations are drawn, so we did not attempt to finetune few-shot prompting due to computational constraints. We tracked uncertainty with the same five stratified folds for every method (mean ± SD and paired differences), but we used only one seed and one draw of demonstrations per fold. Each fold is also scored on only 1,000 examples, which gives a standard error of about 1.2 points per fold.*

    * How about comparisons to the techniques from Projects 1 and 2?

    *Zero-shot accuracy roughly matched logistic regression, but its macro-F1 is much lower because it never predicted neutral. The LoRA model beats our best earlier model, the GRU at 72.4%, by about 11 points while training on only 1,000 examples per fold instead of roughly 440,000. That data efficiency, not the raw accuracy, is the main argument for the LLM. It is highly likely that finetuning over the full data set would massively outperform our earlier models.*

    * You now have a lot of results to consider, think of appropriate ways to display them and support meaningful discussions.

    *We provided the tables in the sections below.*

    * Any serious discussion should also take into account the resource perspective (tradeoffs between improved classification and increased demand for resources).

    *The project 1 and 2 models are far cheaper per forward pass than the LLMs. If high accuracy with limited data is the goal, we prefer the tuned LLM, as we have seen that even with few examples finetuning is effective. Generally, we expect that zero-shot forward passes with our finetuned LLM are not meaningfully more expensive than our earlier smaller models when their boost in accuracy is considered. At very large deployment scales, it is likely that some form of finetuning combined with certain distilation approaches could be the opimal strategy.*

4. In most instances, LLM-based approaches should be motivated by much more than some improved accuracy or F1. To even begin to make a case for the costs and broader impact of LLMs, we need to at a minimum be able to show that these LLM-based approaches achieve something that earlier approaches were not likely to achieve. What could that be?
    * In the tutorial we investigate domain shift. You should investigate that too. How did you obtain out-of-domain data (if you cannot find relevant OOD data, feel free to construct some, even a small sample, but give it some thought, motivate your choices and be critical about the quality of your data)? What did you observe in terms of classification performance?
    * We also investigated the case of robustness to pharaphrastic variation. You should investigate that too. What paraphrasing approach did you use for your task? Does it seem to work well / did you attempt to evaluate it? What was the impact of paraphrastic variation in your classifiers?
    * Is there another way in which you could stress test your models further? Motivate another form of 'stress/robustness test' (another form of domain shift, or some other form of unexpected variation, or even an 'adversarial attack') and see how/if your approach holds up. Why did you choose this specific test? How did you operationalise it? And what did you observe?
5. What are some ideas (other than collecting training data for the specific 'attack') to improve performance, or at least avoid leading users to errors, in (4)? For one of these ideas, can you articulate a brief, but convincing, rationale for its feasibility and for why one should expect it to be effective?

    There are a few ideas that can be used tp imporve performence. below are a few examples.
    1. Hyperparameter tuning (didn't perform it because of computational constraints).
    2. Changing the training procedure, for example the number of epochs, batch size and/or the learning rate.
    3. Temperature scaling.
    3. Confidence thresholds.
To expand on the thresholds, it could be argued that a threshold could help a model abstain from misleading preictions. This approach has been investigated before by Geifman and El-Yaniv (201for Deep neural networks. This approach is known as Selective classification, which enables a model to have a reject option when a prediction falls below a certain probibilalistic threshold.

## Shot Sweep Results (Local Because No Snellius)

We evaluated Qwen2.5-0.5B-Instruct on the same 5,000 SNLI examples at each shot count, using the first 1,000 validation examples from each of five folds. Zero-shot had the highest accuracy in every fold (not just best fold).

| Shots | Correct | Overall accuracy | Accuracy range across folds | Mean fold macro F1 |
|---:|---:|---:|---:|---:|
| 0 | 3,101 / 5,000 | 62.02% | 61.1–62.4% | 0.502 |
| 3 | 2,102 / 5,000 | 42.04% | 38.6–49.6% | 0.308 |
| 6 | 2,482 / 5,000 | 49.64% | 43.1–54.9% | 0.426 |

Within each fold, macro F1 is the average of the F1 scores for entailment, neutral, and contradiction. The fold mean averages the five fold scores. Pooled macro F1 uses all 5,000 predictions to compute one F1 score per class before averaging.

| Shots | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold mean | Pooled macro F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.5039 | 0.5056 | 0.5010 | 0.4998 | 0.4986 | 0.5018 | 0.5017 |
| 3 | 0.2932 | 0.2731 | 0.3994 | 0.3323 | 0.2443 | 0.3085 | 0.3133 |
| 6 | 0.4345 | 0.3385 | 0.4415 | 0.4123 | 0.5017 | 0.4257 | 0.4312 |

Recall by class, pooled across the five folds. Model appears to not like to give neutral label, which is sensibly viewed as an llm bias towards descriptive labels.

| Shots | Entailment recall | Neutral recall | Contradiction recall |
|---:|---:|---:|---:|
| 0 | 91.2% | 0.0% | 94.4% |
| 3 | 99.9% | 0.2% | 25.5% |
| 6 | 99.6% | 9.5% | 39.4% |

## Fine-Tuning Results

We kept the zero-shot prompt from the sweep and trained a separate LoRA adapter for Qwen2.5-0.5B-Instruct on each fold. Each adapter saw the first 1,000 examples from its fold’s training split for one epoch. The premise and hypothesis were the input, and the gold A, B, or C response supplied the training target. We used a batch size of 2 and a learning rate of 0.0002. LoRA updated the attention projections with rank 8, alpha 16, and dropout 0.05 while the base model weights stayed frozen.

| Fold | Optimizer steps | Mean training loss | Final validation loss |
|---:|---:|---:|---:|
| 0 | 500 | 0.2362 | 0.1822 |
| 1 | 500 | 0.2335 | 0.2045 |
| 2 | 500 | 0.2351 | 0.1946 |
| 3 | 500 | 0.2432 | 0.1698 |
| 4 | 500 | 0.2337 | 0.2010 |

Training loss averages the loss on target completion tokens over the epoch. The trainer measured validation loss at step 500 using the final adapter. We then reloaded each saved adapter to score its generated answers.

## Fine-Tuned Model Evaluation

We evaluated each adapter on the first 1,000 validation examples from its matching fold, using the same zero-shot prompts and examples as the base model. Fine-tuning increased accuracy from 3,101/5,000 (62.02%) to 4,175/5,000 (83.50%), a gain of 21.48 percentage points. Accuracy and macro F1 improved in every fold.

| Fold | Base accuracy | Fine-tuned accuracy | Base macro F1 | Fine-tuned macro F1 |
|---|---:|---:|---:|---:|
| 0 | 62.3% | 83.8% | 0.5039 | 0.8370 |
| 1 | 62.4% | 82.8% | 0.5056 | 0.8294 |
| 2 | 62.4% | 83.2% | 0.5010 | 0.8325 |
| 3 | 61.1% | 83.6% | 0.4998 | 0.8380 |
| 4 | 61.9% | 84.1% | 0.4986 | 0.8400 |
| Pooled | 62.02% | 83.50% | 0.5017 | 0.8355 |

| Class | Validation examples | Base recall | Fine-tuned recall | Fine-tuned precision |
|---|---:|---:|---:|---:|
| Entailment | 1,674 | 91.2% | 86.0% | 86.9% |
| Neutral | 1,658 | 0.0% | 79.1% | 75.8% |
| Contradiction | 1,668 | 94.4% | 85.4% | 88.2% |

The largest change was on neutral examples. The base model missed all 1,658. The fine-tuned adapters correctly identified 79.1% of them. Recall fell for entailment and contradiction, but the adapters performed more evenly across the three classes. Across the same 5,000 questions, fine-tuning corrected 1,379 baseline errors and introduced 305 new ones.


## Robustness Evaluation
We compare the accuracy and F1 score of the in-distribution (ID) setting with the following other conditions:
* out-of-distribution (OOD): examples from the MultiNLI dataset, specifically the mismatched validation split.
* premise-hypothesis swap (SWAP): examples where the premise and hypothesis have swapped places.
* paraphrased (PARA): examples where the premise and hypothesis are paraphrased.

| Condition | Accuracy | F1 | ΔAcc vs ID | ΔF1 vs ID | Flip rate vs ID |
|---|---|---|---|---|---|
| ID         | 0.620 ± 0.008   | 0.501 ± 0.004   | n/a        | n/a        | n/a             |
| OOD        | 0.554 ± 0.014   | 0.435 ± 0.010   | -0.066     | -0.066     | n/a             |
| SWAP       | 0.328 ± 0.009   | 0.175 ± 0.004   | -0.292     | -0.326     | 0.400           |
| PARA       | 0.560 ± 0.000   | 0.452 ± 0.000   | -0.066     | -0.054     | 0.503           |


## References
Geifman, Y., & El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. In neural information processing systems (Vol. 30, pp. 4878–4887). https://doi.org/10.48550/arxiv.1705.08500