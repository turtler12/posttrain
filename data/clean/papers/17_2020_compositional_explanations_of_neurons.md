# Compositional Explanations of Neurons

- **ID:** `scholar_dnZ8udEAAAAJ_W3098680936`
- **Authors:** Jesse Mu, Jacob Andreas
- **Year:** 2020
- **Citations:** 259
- **URL:** https://arxiv.org/pdf/2006.14032
- **Source:** google_scholar:dnZ8udEAAAAJ
- **Word count:** 9122

---

Compositional Explanations of Neurons
Jesse Mu
Stanford University
muj@stanford.edu Jacob Andreas MIT CSAIL jda@mit.edu Abstract We describe a procedure for explaining neurons in deep representations by identifying compositional logical concepts that closely approximate neuron behavior. Compared to prior work that uses atomic labels as explanations, analyzing neurons compositionally allows us to more precisely and expressively characterize their behavior. We use this procedure to answer several questions on interpretability in models for vision and natural language processing. First, we examine the kinds of abstractions learned by neurons. In image classification, we find that many neurons learn highly abstract but semantically coherent visual concepts, while other polysemantic neurons detect multiple unrelated features; in natural language inference (NLI), neurons learn shallow lexical heuristics from dataset biases. Second, we see whether compositional explanations give us insight into model performance: vision neurons that detect human-interpretable concepts are positively correlated with task performance, while NLI neurons that fire for shallow heuristics are negatively correlated with task performance. Finally, we show how compositional explanations provide an accessible way for end users to produce simple “copy-paste” adversarial examples that change model behavior in predictable ways. Introduction In this paper, we describe a procedure for automatically explaining logical and perceptual abstractions encoded by individual neurons in deep networks. Prior work in neural network interpretability has found that neurons in models trained for a variety of tasks learn human-interpretable concepts, e.g. faces or parts-of-speech, often without explicit supervision [5, 10, 11, 27]. Yet many existing interpretability methods are limited to ad-hoc explanations based on manual inspection of model visualizations or inputs [10, 26, 27, 35, 38, 39]. To instead automate explanation generation, recent work [5, 11] has proposed to use labeled “probing datasets” to explain neurons by identifying concepts (e.g. dog or verb) closely aligned with neuron behavior. However, the atomic concepts available in probing datasets may be overly simplistic explanations of neurons. A neuron might robustly respond to images of dogs without being exclusively specialized for dog detection; indeed, some have noted the presence of polysemantic neurons in vision models that detect multiple concepts [12, 27]. The extent to which these neurons have learned meaningful perceptual abstractions (versus detecting unrelated concepts) remains an open question. More generally, neurons may be more accurately characterized not just as simple detectors, but rather as operationalizing complex decision rules composed of multiple concepts (e.g. dog faces, cat bodies, and car windows). Existing tools are unable to surface such compositional concepts automatically. We propose to generate explanations by searching for logical forms defined by a set of composition operators over primitive concepts (Figure 1). Compared to previous work [5], these explanations serve as better approximations of neuron behavior, and identify behaviors that help us answer a variety of interpretability questions across vision and natural language processing (NLP) models. First, what kind of logical concepts are learned by deep models in vision and NLP? Second, do the 34th Conference on Neural Information Processing Systems (NeurIPS 2020), Vancouver, Canada.

(e) logical forms L(x) (d) concepts C(x) blue IoU .006 water IoU .14 river IoU .08 NOT blue IoU .004 water OR river IoU .15 (water OR river) AND NOT blue IoU .16 Intersection Neuron + Concept (f) IoU (b) neuron f483(x) (a) inputs x (c) neuron masks M483(x)
Figure 1: Given a set of inputs (a) and scalar neuron activations (b) converted into binary masks (c), we generate an explanation via beam search, starting with an inventory of primitive concepts (d), then incrementally building up more complex logical forms (e). We attempt to maximize the IoU score of an explanation (f); depicted is the IoU of M483(x) and (water OR river) AND NOT blue. quality and interpretability of these learned concepts relate to model performance? Third, can we use the logical concepts encoded by neurons to control model behavior in predictable ways? We find that:
1. Neurons learn compositional concepts: in image classification, we identify neurons that learn meaningful perceptual abstractions (e.g. tall structures) and others that fire for unrelated concepts. In natural language inference (NLI), we show that shallow heuristics (based on e.g. gender and lexical overlap) are not only learned, but reified in individual neurons.
2. Compositional explanations help predict model accuracy, but interpretability is not always associated with accurate classification: in image classification, human-interpretable abstractions are correlated with model performance, but in NLI, neurons that reflect shallower heuristics are anticorrelated with performance.
3. Compositional explanations allow users to predictably manipulate model behavior: we can generate crude “copy-paste” adversarial examples based on inserting words and image patches to target individual neurons, in contrast to black-box approaches [1, 36, 37]. Generating compositional explanations Consider a neural network model f that maps inputs x to vector representations r ∈Rd. f might be a prefix of a convolutional network trained for image classification or a sentence embedding model trained for a language processing task. Now consider an individual neuron fn(x) ∈R and its activation on a set of concrete inputs (e.g. ResNet-18 [15] layer 4 unit 483; Figure 1a–b). How might we explain this neuron’s behavior in human-understandable terms? The intuition underlying our approach is shared with the NetDissect procedure of Bau et al. [5]; here we describe a generalized version. The core of this intuition is that a good explanation is a description (e.g. a named category or property) that identifies the same inputs for which fn activates. Formally, assume we have a space of pre-defined atomic concepts C ∈C where each concept is a function C : x 7→{0, 1} indicating whether x is an instance of C. For image pixels, concepts are image segmentation masks; for the water concept, C(x) is 1 when x is an image region containing water (Figure 1d). Given some measure δ of the similarity between neuron activations and concepts, NetDissect explains the neuron fn by searching for the concept C that is most similar: EXPLAIN-NETDISSECT(n) = arg max C∈C δ(n, C). (1) While δ can be arbitrary, Bau et al. [5] first threshold the continuous neuron activations fn(x) into binary masks Mn(x) ∈{0, 1} (Figure 1c). This can be done a priori (e.g. for post-ReLU activations, thresholding above 0), or by dynamically thresholding above a neuron-specific percentile. We can then compare binary neuron masks and concepts with the Intersection over Union score (IoU, or Jaccard similarity; Figure 1f): δ(n, C) ≜IoU(n, C) = X x 1(Mn(x) ∧C(x)) X x 1(Mn(x) ∨C(x))

. (2)

Compositional search. The procedure described in Equation 1 can only produce explanations from the fixed, pre-defined concept inventory C. Our main contribution is to combinatorially expand the set of possible explanations to include logical forms L(C) defined inductively over C via composition operations such as disjunction (OR), conjunction (AND), and negation (NOT), e.g. (L1 AND L2)(x) = L1(x) ∧L2(x) (Figure 1e). Formally, if Ωη is the set of η-ary composition functions, define L(C):
1. Every primitive concept is a logical form: ∀C ∈C, we have C ∈L(C).
2. Any composition of logical forms is a logical form: ∀η, ω ∈Ωη, (L1, . . . , Lη) ∈L(C)η, where L(C)η is the set of η-tuples of logical forms in L(C), we have ω(L1, . . . , Lη) ∈L(C). Now we search for the best logical form L ∈L(C): EXPLAIN-COMP(n) = arg max L∈L(C) IoU(n, L). (3) The arg max in Equation 3 ranges over a structured space of compositional expressions, and has the form of an inductive program synthesis problem [23]. Since we cannot exhaustively search L(C), in practice we limit ourselves to formulas of maximum length N, by iteratively constructing formulas from primitives via beam search with beam size B = 10. At each step of beam search, we take the formulas already present in our beam, compose them with new primitives, measure IoU of these new formulas, and keep the top B new formulas by IoU, as shown in Figure 1e. Tasks The procedure we have described above is model- and task-agnostic. We apply it to two tasks in vision and NLP: first, we investigate a scene recognition task explored by the original NetDissect work [5], which allows us to examine compositionality in a task where neuron behavior is known to be reasonably well-characterized by atomic labels. Second, we examine natural language inference (NLI): an example of a seemingly challenging NLP task which has recently come under scrutiny due to models’ reliance on shallow heuristics and dataset biases [13, 14, 22, 25, 30, 37]. We aim to see whether compositional explanations can uncover such undesirable behaviors in NLI models. street (scene) pink (color) flower (object) headboard (part)
Figure 2: Example concepts from the
Broden dataset [5], reproduced with permission. Image Classification. NetDissect [5] examines whether a convolutional neural network trained on a scene recognition task has learned detectors that correspond to meaningful abstractions of objects. We take the final 512- unit convolutional layer of a ResNet-18 [15] trained on the Places365 dataset [40], probing for concepts in the ADE20k scenes dataset [41] with atomic concepts C defined by annotations in the Broden dataset [5]. There are 1105 unique concepts in ADE20k, categorized by Scene, Object, Part, and Color (see Figure 2 for examples). Broden has pixel-level annotations, so for each input image X ∈RH×W , inputs are indexed by pixels (i, j): xi,j ∈X. Let fn(xi,j) be the activation of the nth neuron at position (i, j) of the image X, after the neuron’s activation map has been bilinearly upsampled from layer dimensions Hl × Wl to the segmentation mask dimensions H × W. Following [5], we create neuron masks Mn(x) via dynamic thresholding: let Tn be the threshold such that P(fn(x) > Tn) = 0.005 over all inputs x ∈X. Then Mn(x) = 1(fn(x) > Tn). For composition, we use operations AND (∧), OR (∨), and NOT (¬), leaving more complex operations (e.g. relations like ABOVE and BELOW) for future work. NLI. Given premise and hypothesis sentences, the task of NLI is to determine whether the premise entails the hypothesis, contradicts it, or neither (neutral). We investigate a BiLSTM baseline architecture proposed by [7]. A bidirectional RNN encodes both the premise and hypothesis to form 512-d representations. Both representations, and their elementwise product and difference, are then concatenated to form a 2048-d representation that is fed through a multilayer perceptron (MLP) with two 1024-d layers with ReLU nonlinearities and a final softmax layer. This model is trained on the Stanford Natural Language Inference (SNLI) corpus [6] which consists of 570K sentence pairs. Neuron-level explanations of NLP models have traditionally analyzed how RNN hidden states detect word-level features as the model passes over the input sequence [4, 10], but in most NLI models, these

0.00 0.25 0.50 0.75 1.00 1 2 3 Max formula length NLI 0.05 0.10 0.15 0.20 0.25 1234 Max formula length IoU Vision
Figure 3: Distribution of IoU versus max formula
length. The line indicates mean IoU. N = 1 is equivalent to NetDissect [5]; IoU scores steadily increase as max formula length increases. Unit 106 bullring OR pitch OR volleyball court OR batters box OR baseball stadium OR baseball field OR tennis court OR badminton court AND (NOT football field) AND (NOT railing) IoU 0.05 →0.12 →0.17
Figure 4: NetDissect [5] assigns unit 106 the label bullring, but in reality it is detects general sports fields, except football fields, as revealed by the length 3 and length 10 explanations. RNN features are learned early and are often quite distant from the final sentence representation used for prediction. Instead, we analyze the MLP component, probing the 1024 neurons of the penultimate hidden layer for sentence-level explanations, so our inputs x are premise-hypothesis pairs. We use the SNLI validation set as our probing dataset (10K examples). As our features, we take the Penn Treebank part of speech tags (labeled by SpaCy1) and the 2000 most common words appearing in the dataset. For each of these we create 2 concepts that indicate whether the word or part-of-speech appears in the premise or hypothesis. Additionally, to detect whether models are using lexical overlap heuristics [25], we define 4 concepts indicating that the premise and hypothesis have more than 0%, 25%, 50%, or 75% overlap, as measured by IoU between the unique words. For our composition operators, we keep AND, OR, and NOT; in addition, to capture the idea that neurons might fire for groups of words with similar meanings, we introduce the unary NEIGHBORS operator. Given a word feature C, let the neighborhood N(C) be the set of 5 closest words C′ to C, as measured by their cosine distance in GloVe embedding space [28]. Then, NEIGHBORS(C)(x) = W C′∈N(C) C′(x) (i.e. the logical OR across all neighbors). Finally, since these are post-ReLU activations, instead of dynamically thresholding we simply define our neuron masks Mn(x) = 1(fn(x) > 0). There are many “dead” neurons in the model, and some neurons fire more often than others; we limit our analysis to neurons that activate reliably across the dataset, defined as being active at least 500 times (5%) across the 10K examples probed. Do neurons learn compositional concepts? Image Classification.
Figure 3 (left) plots the distribution of IoU scores for the best concepts found for each neuron as we increase the maximum formula length N. When N = 1, we get EXPLAIN- NETDISSECT, with a mean IoU of 0.059; as N increases, IoU increases up to 0.099 at N = 10, a statistically significant 68% increase (p = 2 × 10−9). We see diminishing returns after length 10, so we conduct the rest of our analysis with length 10 logical forms. The increased explanation quality suggests that our compositional explanations indeed detect behavior beyond simple atomic labels:
Figure 4 shows an example of a bullring detector which is actually revealed to detect fields in general. We can now answer our first question from the introduction: are neurons learning meaningful abstractions, or firing for unrelated concepts? Both happen: we manually inspected a random sample of 128 neurons in the network and their length 10 explanations, and found that 69% learned some meaningful combination of concepts, while 31% were polysemantic, firing for at least some unrelated concepts. The 88 “meaningful” neurons fell into 3 categories (examples in Figure 5; more in Appendix C; Appendix A.1 reports concept uniqueness and granularity across formula lengths): 1. 50 (57%) learn a perceptual abstraction that is also lexically coherent, in that the primitive words in the explanation are semantically related (e.g. to towers or bathrooms; Figure 5a). 2. 28 (32%) learn a perceptual abstraction that is not lexically coherent, as the primitives are not obviously semantically related. For example, cradle OR autobus OR fire escape is a vertical rails detector, but we have no annotations of vertical rails in Broden (Figure 5b). 3. 10 (12%) have the form L1 AND NOT L2, which we call specialization. They detect more specific variants of Broden concepts (e.g. (water OR river) AND NOT blue; Figure 5c). 1https://spacy.io/

Unit 192 skyscraper OR lighthouse OR water tower
IoU 0.06
Unit 310 sink OR bathtub OR toilet
IoU 0.16
Unit 483 (water OR river) AND NOT blue
IoU 0.13
Unit 432 attic AND (NOT floor) AND (NOT bed) IoU 0.15
Unit 102 cradle OR autobus OR fire escape
IoU 0.12
Unit 321 ball pit OR orchard OR bounce game
IoU 0.12
Unit 439 bakery OR bank vault OR shopfront
IoU 0.08
Unit 314 operating room OR castle OR bathroom
IoU 0.05
(a) abstraction (lexical and perceptual) (b) abstraction (perceptual only) (c) specialization (d) polysemanticity
Figure 5: Image classification explanations categorized by semantically coherent abstraction (a–b) and specialization (c), and unrelated polysemanticity (d). For clarity, logical forms are length N = 3. Unit 870 (gender-sensitive) ((((NOT hyp:man) AND pre:man) OR hyp:eating) AND (NOT pre:woman)) OR hyp:dancing IoU 0.123 wentail -0.046 wneutral -0.021 wcontra 0.040 Pre A guy pointing at a giant blackberry. Hyp A woman tearing down a giant display. Act 29.31 True contra Pred contra Pre A man in a hat is working with…flowers. Hyp Women are working with flowers. Act 27.64 True contra Pred contra Unit 15 (sitting only in hypothesis) hyp:eating OR hyp:sitting OR hyp:sleeping OR hyp:sits AND (NOT pre:sits) IoU 0.239 wentail -0.083 wneutral -0.059 wcontra 0.086 Pre A person…is walking through an airport. Hyp A woman sits in the lobby waiting on the doctor. Act 30.68 True contra Pred contra Pre A man jumps over another man… Hyp Two men are sitting down, watching the game. Act 27.64 True contra Pred contra Unit 99 (high overlap) ((NOT hyp:JJ) AND overlap-75% AND (NOT pre:people)) OR pre:basket OR pre:tv IoU 0.118 wentail 0.043 wneutral -0.029 wcontra -0.021 Pre A woman in a light blue jacket is riding a bike. Hyp A women in a jacket riding a bike. Act 19.13 True entail Pred entail Pre A girl in a pumpkin dress sitting at a table. Hyp There is a girl in a pumpkin dress sitting at a table. Act 17.84 True entail Pred entail Unit 473 (unclear) ((NOT hyp:sleeping) AND (pre:NN OR pre:NNS)) AND (NOT hyp:alone) AND (NOT hyp:nobody) IoU 0.586 wentail 0.020 wneutral 0.016 wcontra -0.050 Pre A gentleman in a striped shirt gesturing with a stick… Hyp A gentleman in a striped shirt joyously gesturing. Act 31.62 True neutral Pred neutral Pre An Asian man in a…uniform diving…in a game. Hyp A person in a uniform does something. Act 29.76 True neutral Pred entail
Figure 6: NLI length 5 explanations. For each neuron, we show the explanation (e.g. pre:x indicates x appears in the premise), IoU, class weights w{entail,neutral,contra}, and activations for 2 examples. The observation that IoU scores do not increase substantially past length 10 corroborates the finding of [12], who also note that few neurons detect more than 10 unique concepts in a model. Our procedure, however, allows us to more precisely characterize whether these neurons detect abstractions or unrelated disjunctions of concepts, and identify more interesting cases of behavior (e.g. specialization). While composition of Broden annotations explains a majority of the abstractions learned, there is still considerable unexplained behavior. The remaining behavior could be due to noisy activations, neuron misclassifications, or detection of concepts absent from Broden.

NLI. NLI IoU scores reveal a similar trend (Figure 3, right): as we increase the maximum formula length, we account for more behavior, though scores continue increasing past length 30. However, short explanations are already useful: Figure 6, Figure 9 (explained later), and Appendix D show example length 5 explanations, and Appendix A.2 reports on the uniqueness of these concepts across formula lengths. Many neurons correspond to simple decision rules based mostly on lexical features: for example, several neurons are gender sensitive (Unit 870), and activate for contradiction when the premise, but not the hypothesis, contains the word man. Others fire for verbs that are often associated with a specific label, such as sitting, eating, or sleeping. Many of these words have high pointwise mutual information (PMI) with the class prediction; as noted by [14], the top two highest words by PMI with contradiction are sleeping (15) and nobody (39, Figure 9). Still others (99) fire when there is high lexical overlap between premise and hypothesis, another heuristic in the literature [25]. Finally, there are neurons that are not well explained by this feature set (473). In general, we have found that many of the simple heuristics [14, 25] that make NLI models brittle to out-of-distribution data [13, 22, 37] are actually reified as individual features in deep representations. Do interpretable neurons contribute to model accuracy? 0.76 0.80 0.84 0.88 0.2 0.4 0.6 IoU NLI 0.4 0.6 0.8 0.1 0.2 IoU Accuracy when firing Vision −0.65 −0.60 −0.55 −0.50 Max formula length 0.225 0.250 0.275 0.300 Max formula length Correlation
Figure 7: Top: neuron IoU versus model accuracy over inputs where the neuron is active for vision (length 10) and NLI (length 3). Bottom: Pearson correlation between these quantities versus max formula length. A natural question to ask is whether it is empirically desirable to have more (or less) interpretable neurons, with respect to the kinds of concepts identified above. To answer this, we measure the performance of the entire model on the task of interest when the neuron is activated. In other words, for neuron n, what is the model accuracy on predictions for inputs where Mn(x) = 1? In image classification, we find that the more interpretable the neuron (by IoU), the more accurate the model is when the neuron is active (Figure 7, left; r = 0.31, p < 1e −13); the correlation increases as the formula length increases and we are better able to explain neuron behavior. Given that we are measuring abstractions over the human-annotated features deemed relevant for scene classification, this suggests, perhaps unsurprisingly, that neurons that detect more interpretable concepts are more accurate. However, when we apply the same analysis to the NLI model, the opposite trend occurs: neurons that we are better able to explain are less accurate (Figure 7, right; r = −0.60, p < 1e−08). Unlike vision, most sentence-level logical descriptions recoverable by our approach are spurious by definition, as they are too simple compared to the true reasoning required for NLI. If a neuron can be accurately summarized by simple deterministic rules, this suggests the neuron is making decisions based on spurious correlations, which is reflected by the lower performance. Analogously, the more restricted our feature set (by maximum formula length), the better we capture this anticorrelation. One important takeaway is that the “interpretability” of these explanations is not a priori correlated with performance, but rather dependent on the concepts we are searching for: given the right concept space, our method can identify behaviors that may be correlated or anticorrelated with task performance. Can we target explanations to change model behavior? Finally, we see whether compositional explanations allow us to manipulate model behavior. In both models, we have probed the final hidden representation before a final softmax layer produces the class predictions. Thus, we can measure a neuron’s contribution to a specific class with the weight between the neuron and the class, and see whether constructing examples that activate (or inhibit) these neurons leads to corresponding changes in predictions. We call these “copy-paste” adversarial examples to differentiate them from standard adversarial examples involving imperceptible perturbations [36]. Image Classification.
Figure 8 shows some Places365 classes along with the neurons that most contribute to the class as measured by the connection weight. In many cases, these connections are

swimming hole (water OR river) AND (NOT blue) forest-broad OR waterfall OR forest-needle 0.38 creek OR waterfall OR desert-sand 0.27 0.29 swimming hole swimming hole swimming hole swimming hole grotto grotto grotto hot spring ResNet18 AlexNet ResNet50 DenseNet161 clean room pool table OR machine OR bank vault martial arts gym OR ice OR fountain 0.34 batters box OR martial arts gym OR clean room 0.32 0.34 corridor corridor corridor corridor clean room alcove igloo corridor ResNet18 AlexNet ResNet50 DenseNet161 fire escape fire escape OR bridge OR staircase house OR porch OR townhouse 0.57 cradle OR autobus OR fire escape 0.26 0.30 street street street street fire escape street cradle fire escape ResNet18 AlexNet ResNet50 DenseNet161 viaduct aqueduct OR viaduct OR cloister-indoor bridge OR viaduct OR aqueduct 0.48 washer OR laundromat OR viaduct 0.36 0.46 forest path forest path forest path forest path viaduct viaduct viaduct laundromat ResNet18 AlexNet ResNet50 DenseNet161
Figure 8: “copy-paste” adversarial examples for vision. For each scene (with 3 example images at bottom), the neuron that contribute most (by connection weight) are shown, along with their length 3 explanations. We target the bold explanations to crudely modify an input image and change the prediction towards/away from the scene. In the top-right corner, the left-most image is presented to the model (with predictions from 4 models shown); we modify the image to the right-most image, which changes the model prediction(s). Unit 39 (nobody in hypothesis) hyp:nobody AND (NOT pre:hair) AND (NOT pre:RB) AND (NOT pre:’s) IoU 0.465 wentail -0.117 wneutral -0.053 wcontra 0.047 Pre Three women prepare a meal in a kitchen. Orig Hyp The ladies are cooking. Adv Hyp Nobody but the ladies are cooking. True entail →neutral Pred entail →contra Unit 133 (couch words in hypothesis) NEIGHBORS(hyp:couch) OR hyp:inside OR hyp:home OR hyp:indoors OR hype:eating IoU 0.202 wentail -0.125 wneutral -0.024 wcontra 0.088 Pre 5 women sit around a table doing some crafts. Orig Hyp 5 women sit around a table. Adv Hyp 5 women sit around a table near a couch. True entail →neutral Pred entail →contra Unit 15 (sitting only in hypothesis) hyp:eating OR hyp:sitting OR hyp:sleeping OR hyp:sits AND (NOT pre:sits) IoU 0.239 wentail -0.083 wneutral -0.059 wcontra 0.086 Orig Pre A blond woman is holding 2 golf balls while reaching down into a golf hole. Adv Pre A blond woman is holding 2 golf balls. Hyp A blond woman is sitting down. True contra →neutral Pred contra →contra Unit 941 (inside/indoors in hypothesis) hyp:inside OR hyp:not OR hyp:indoors OR hyp:moving OR hyp:something IoU 0.151 wentail 0.086 wneutral -0.030 wcontra -0.023 Orig Pre Two people are sitting in a station. Adv Pre Two people are sitting in a pool. Hyp A couple of people are inside and not standing. True entail →neutral Pred entail →entail adv adv adv adv adv adv adv adv
Figure 9: “copy-paste” adversarial examples for NLI. Taking an example from SNLI, we construct an adversarial (adv) premise or hypothesis which changes the true label and results in an incorrect model prediction (original label/prediction adv −−→adversarial label/prediction). sensible; water, foliage, and rivers contribute to a swimming hole prediction; houses, staircases, and fire escape (objects) contribute to fire escape (scene). However, the explanations in bold involve polysemanticity or spurious correlations. In these cases, we found it is possible to construct a “copy-paste” example which uses the neuron explanation to predictably alter the prediction.2 In some cases, these adversarial examples are generalizable across networks besides the probed ResNet-18, causing the same behavior across AlexNet [24], ResNet-50 [15], and DenseNet-161 [21], all trained on Places365. For example, one major contributor to the swimming hole scene (top-left) is a neuron that fires for non-blue water; making the water blue switches the prediction to grotto in many models. The consistency of this misclassification suggests that models are detecting underlying biases in the 2Appendix B tests sensitivity of these examples to size and position of the copy-pasted subimages.

training data. Other examples include a neuron contributing to clean room that also detects ice and igloos; putting an igloo in a corridor causes a prediction to shift from corridor to clean room, though this does not occur across models, suggesting that this is an artifact specific to this model. NLI. In NLI, we are able to trigger similar behavior by targeting spurious neurons (Figure 9). Unit 39 (top-left) detects the presence of nobody in the hypothesis as being highly indicative of contradiction. When creating an adversarial example by adding nobody to the original hypothesis, the true label shifts from entailment to neutral, but the model predicts contradiction. Other neurons predict contradiction when couch-related words (Unit 133) or sitting (Unit 15) appear in the hypothesis, and can be similarly targeted. Overall, these examples are reminiscent of the image-patch attacks of [9], adversarial NLI inputs [1, 37], and the data collection process for recent counterfactual NLI datasets [13, 22], but instead of searching among neuron visualizations or using black-box optimization to synthesize examples, we use explanations as a transparent guide for crafting perturbations by hand. Related Work Interpretability. Interpretability in deep neural networks has received considerable attention over the past few years. Our work extends existing work on generating explanations for individual neurons in deep representations [4, 5, 10–12, 27], in contrast to analysis or probing methods that operate at the level of entire representations (e.g. [2, 19, 29]). Neuron-level explanations are fundamentally limited, since they cannot detect concepts distributed across multiple neurons, but this has advantages: first, neuron-aligned concepts offer evidence for representations that are disentangled with respect to concepts of interest; second, they inspect unmodified “surface-level” neuron behavior, avoiding recent debates on how complex representation-level probing methods should be [18, 29]. Complex explanations. In generating logical explanations of model behavior, one related work is the Anchors procedure of [33], which finds conjunctions of features that “anchor” a model’s prediction in some local neighborhood in input space. Unlike Anchors, we do not explain local model behavior, but rather globally consistent behavior of neurons across an entire dataset. Additionally, we use not just conjunctions, but more complex compositions tailored to the domain of interest. As our compositional formulas increase in complexity, they begin to resemble approaches to generating natural language explanations of model decisions [2, 8, 16, 17, 31]. These methods primarily operate at the representation level, or describe rationales for individual model predictions. One advantage of our logical explanations is that they are directly grounded in features of the data and have explicit measures of quality (i.e. IoU), in contrast to language explanations generated from black-box models that themselves can be uninterpretable and error-prone: for example, [17] note that naive language explanation methods often mention evidence not directly present in the input. Dataset biases and adversarial examples. Complex neural models are often brittle: they fail to generalize to out-of-domain data [3, 13, 22, 32] and are susceptible to adversarial attacks where inputs are subtly modified in a way that causes a model to fail catastrophically [34, 36, 37]. This may be due in part to biases in dataset collection [3, 14, 30, 32], and models fail on datasets which eliminate these biases [3, 13, 22, 32]. In this work we suggest that these artifacts are learned to the degree that we can identify specific detectors for spurious features in representation space, enabling “copy-paste” adversarial examples constructed solely based on the explanations of individual neurons. Discussion We have described a procedure for obtaining compositional explanations of neurons in deep representations. These explanations more precisely characterize the behavior learned by neurons, as shown through higher measures of explanation quality (i.e. IoU) and qualitative examples of models learning perceptual abstractions in vision and spurious correlations in NLI. Specifically, these explanations (1) identify abstractions, polysemanticity, and spurious correlations localized to specific units in the representation space of deep models; (2) can disambiguate higher versus lower quality neurons in a model with respect to downstream performance; and (3) can be targeted to create “copy-paste” adversarial examples that predictably modify model behavior.

Several unanswered questions emerge:
1. We have limited our analysis in this paper to neurons in the penultimate hidden layers of our networks. Can we probe other layers, and better understand how concepts are formed and composed between the intermediate layers of a network (cf. [27])?
2. Does model pruning [20] more selectively remove the “lower quality” neurons identified by this work?
3. To what extent can the programs implied by our explanations serve as drop-in approximations of neurons, thus obviating the need for feature extraction in earlier parts of the network? Specifically, can we distill a deep model into a simple classifier over binary concept detectors defined by our neuron explanations?
4. If there is a relationship between neuron interpretability and model accuracy, as Section 5 has suggested, can we use neuron interpretability as a regularization signal during training, and does encouraging neurons to learn more interpretable abstractions result in better downstream task performance? Reproducibility Code and data are available at github.com/jayelm/compexp. Broader Impact Tools for model introspection and interpretation are crucial for better understanding the behavior of black-box models, especially as they make increasingly important decisions in high-stakes societal applications. We believe that the explanations generated in this paper can help unveil richer concepts that represent spurious correlations and potentially problematic biases in models, thus helping practitioners better understand the decisions made by machine learning models. Nonetheless, we see two limitations with this method as it stands: (1) it currently requires technical expertise to implement, limiting usability by non-experts; (2) it relies on annotated datasets which may be expensive to collect, and may be biased in the kinds of features they contain (or omit). If a potential feature of interest is not present in the annotated dataset, it cannot appear in an explanation. Both of these issues can be ameliorated with future work in (1) building easier user interfaces for explainability, and (2) reducing data annotation requirements. In high stakes cases, e.g. identifying model biases, care should also be taken to avoid relying too heavily on these explanations as causal proof that a model is encoding a concept, or assuming that the absence of an explanation is proof that the model does not encode the concept (or bias). We provide evidence that neurons exhibit surface-level behavior that is well-correlated with human-interpretable concepts, but by themselves, neuron-level explanations cannot identify the full array of concepts encoded in representations, nor establish definitive causal chains between inputs and decisions. Acknowledgments and Disclosure of Funding Thanks to David Bau, Alex Tamkin, Mike Wu, Eric Chu, and Noah Goodman for helpful comments and discussions, and to anonymous reviewers for useful feedback. This work was partially supported by a gift from NVIDIA under the NVAIL grant program. JM is supported by an NSF Graduate Research Fellowship and the Office of Naval Research Grant ONR MURI N00014-16-1-2007. References [1] M. Alzantot, Y. S. Sharma, A. Elgohary, B.-J. Ho, M. Srivastava, and K.-W. Chang. Generating natural language adversarial examples. In Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, 2018. [2] J. Andreas, A. Dragan, and D. Klein. Translating neuralese. In Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 232–242, 2017.

[3] A. Barbu, D. Mayo, J. Alverio, W. Luo, C. Wang, D. Gutfreund, J. Tenenbaum, and B. Katz. ObjectNet: A large-scale bias-controlled dataset for pushing the limits of object recognition models. In Advances in Neural Information Processing Systems, pages 9448–9458, 2019. [4] A. Bau, Y. Belinkov, H. Sajjad, N. Durrani, F. Dalvi, and J. Glass. Identifying and controlling important neurons in neural machine translation. In International Conference on Learning Representations, 2019. [5] D. Bau, B. Zhou, A. Khosla, A. Oliva, and A. Torralba. Network dissection: Quantifying interpretability of deep visual representations. In Proceedings of the IEEE conference on Computer Vision and Pattern Recognition, pages 6541–6549, 2017. [6] S. Bowman, G. Angeli, C. Potts, and C. D. Manning. A large annotated corpus for learning natural language inference. In Proceedings of the 2015 Conference on Empirical Methods in Natural Language Processing, pages 632–642, 2015. [7] S. Bowman, J. Gauthier, A. Rastogi, R. Gupta, C. D. Manning, and C. Potts. A fast unified model for parsing and sentence understanding. In Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 1466–1477, 2016. [8] O.-M. Camburu, T. Rocktäschel, T. Lukasiewicz, and P. Blunsom. e-SNLI: natural language inference with natural language explanations. In Advances in Neural Information Processing Systems, pages 9539–9549, 2018. [9] S. Carter, Z. Armstrong, L. Schubert, I. Johnson, and C. Olah. Activation atlas. Distill, 4(3):e15, 2019. [10] F. Dalvi, N. Durrani, H. Sajjad, Y. Belinkov, A. Bau, and J. Glass. What is one grain of sand in the desert? Analyzing individual neurons in deep NLP models. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 33, pages 6309–6317, 2019. [11] F. Dalvi, A. Nortonsmith, A. Bau, Y. Belinkov, H. Sajjad, N. Durrani, and J. Glass. NeuroX: A toolkit for analyzing individual neurons in neural networks. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 33, pages 9851–9852, 2019. [12] R. Fong and A. Vedaldi. Net2vec: Quantifying and explaining how concepts are encoded by filters in deep neural networks. In Proceedings of the IEEE conference on Computer Vision and Pattern Recognition, pages 8730–8738, 2018. [13] M. Gardner, Y. Artzi, V. Basmova, J. Berant, B. Bogin, S. Chen, P. Dasigi, D. Dua, Y. Elazar, A. Gottumukkala, et al. Evaluating NLP models via contrast sets. arXiv preprint arXiv:2004.02709, 2020. [14] S. Gururangan, S. Swayamdipta, O. Levy, R. Schwartz, S. Bowman, and N. A. Smith. Annotation artifacts in natural language inference data. In Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 2 (Short Papers), pages 107–112, 2018. [15] K. He, X. Zhang, S. Ren, and J. Sun. Deep residual learning for image recognition. In Proceedings of the IEEE conference on Computer Vision and Pattern Recognition, pages 770–778, 2016. [16] L. A. Hendricks, Z. Akata, M. Rohrbach, J. Donahue, B. Schiele, and T. Darrell. Generating visual explanations. In Proceedings of the European Conference on Computer Vision, pages 3–19, 2016. [17] L. A. Hendricks, R. Hu, T. Darrell, and Z. Akata. Grounding visual explanations. In Proceedings of the European Conference on Computer Vision, pages 264–279, 2018. [18] J. Hewitt and P. Liang. Designing and interpreting probes with control tasks. In Proceedings of the
2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP), pages 2733–2743, 2019. [19] J. Hewitt and C. D. Manning. A structural probe for finding syntax in word representations. In Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers), pages 4129–4138, 2019. [20] G. Hinton, O. Vinyals, and J. Dean. Distilling the knowledge in a neural network. arXiv preprint arXiv:1503.02531, 2015. [21] G. Huang, Z. Liu, L. Van Der Maaten, and K. Q. Weinberger. Densely connected convolutional networks. In Proceedings of the IEEE conference on Computer Vision and Pattern Recognition, pages 4700–4708, 2017.

[22] D. Kaushik, E. Hovy, and Z. C. Lipton. Learning the difference that makes a difference with counterfactually-augmented data. In International Conference on Learning Representations (ICLR), 2020. [23] E. Kitzelmann. Inductive programming: A survey of program synthesis techniques. In International workshop on approaches and applications of inductive programming, pages 50–73. Springer, 2009. [24] A. Krizhevsky, I. Sutskever, and G. E. Hinton. ImageNet classification with deep convolutional neural networks. In Advances in Neural Information Processing Systems, pages 1097–1105, 2012. [25] T. McCoy, E. Pavlick, and T. Linzen. Right for the wrong reasons: Diagnosing syntactic heuristics in natural language inference. In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, pages 3428–3448, 2019. [26] A. Nguyen, A. Dosovitskiy, J. Yosinski, T. Brox, and J. Clune. Synthesizing the preferred inputs for neurons in neural networks via deep generator networks. In Advances in Neural Information Processing Systems, pages 3387–3395, 2016. [27] C. Olah, N. Cammarata, L. Schubert, G. Goh, M. Petrov, and S. Carter. Zoom in: An introduction to circuits. Distill, 5(3):e00024–001, 2020. [28] J. Pennington, R. Socher, and C. D. Manning. GloVe: Global vectors for word representation. In Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing, pages 1532–1543, 2014. [29] T. Pimentel, J. Valvoda, R. H. Maudslay, R. Zmigrod, A. Williams, and R. Cotterell. Information-theoretic probing for linguistic structure. arXiv preprint arXiv:2004.03061, 2020. [30] A. Poliak, J. Naradowsky, A. Haldar, R. Rudinger, and B. Van Durme. Hypothesis only baselines in natural language inference. In Proceedings of the Seventh Joint Conference on Lexical and Computational Semantics, pages 180–191, 2018. [31] N. F. Rajani, B. McCann, C. Xiong, and R. Socher. Explain yourself! Leveraging language models for commonsense reasoning. In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, pages 4932–4942, 2019. [32] B. Recht, R. Roelofs, L. Schmidt, and V. Shankar. Do ImageNet classifiers generalize to ImageNet? In International Conference on Machine Learning, pages 5389–5400, 2019. [33] M. T. Ribeiro, S. Singh, and C. Guestrin. Anchors: High-precision model-agnostic explanations. In Thirty-Second AAAI Conference on Artificial Intelligence, 2018. [34] M. T. Ribeiro, S. Singh, and C. Guestrin. Semantically equivalent adversarial rules for debugging NLP models. In Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 856–865, 2018. [35] K. Simonyan, A. Vedaldi, and A. Zisserman. Deep inside convolutional networks: Visualising image classification models and saliency maps. arXiv preprint arXiv:1312.6034, 2013. [36] C. Szegedy, W. Zaremba, I. Sutskever, J. Bruna, D. Erhan, I. Goodfellow, and R. Fergus. Intriguing properties of neural networks. In International Conference on Learning Representations, 2014. [37] E. Wallace, S. Feng, N. Kandpal, M. Gardner, and S. Singh. Universal adversarial triggers for attacking and analyzing nlp. In Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP), pages 2153–2162, 2019. [38] M. D. Zeiler and R. Fergus. Visualizing and understanding convolutional networks. In European Conference on Computer Vision, pages 818–833. Springer, 2014. [39] B. Zhou, A. Khosla, A. Lapedriza, A. Oliva, and A. Torralba. Object detectors emerge in deep scene CNNs. In International Conference on Learning Representations, 2015. [40] B. Zhou, A. Lapedriza, A. Khosla, A. Oliva, and A. Torralba. Places: A 10 million image database for scene recognition. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2017. [41] B. Zhou, H. Zhao, X. Puig, S. Fidler, A. Barriuso, and A. Torralba. Scene parsing through ADE20K dataset. In Proceedings of the IEEE conference on Computer Vision and Pattern Recognition, pages 633–641, 2017.

A
Concept uniqueness and granularity
Here, we report statistics about the uniqueness of neuron concepts, as we increase the maximum formula length of our explanations. Concept Count Length Vision Concept Length NLI Figure S1: Number of repeated concepts across probed vision and NLI models, by maximum formula length. Table S1: For probed Image Classification and NLI models, average number of occurrences of each detected concept and percentage of detected concepts that are unique (i.e. appear only once). Image Classification NLI N Mean concept count % unique Mean concept count % unique 2.61 42% 3.30 39% 1.03 97% 1.20 86% 1.01 99% 1.04 96% 1.00 100% 1.00 100% A.1 Image Classification Figure S1 (left) plots the number of times each unique concept appears across the 512 units of ResNet- 18 as the maximum formula length increases. Table S1 displays the mean number of occurrences per concept, and percentage of concepts occurring that are unique (i.e. occur only once). At length 1 (equivalent to NetDissect), many concepts appear multiple times, where only 42% of concepts occur only once and the mean number of occurrences is 2.61. But uniqueness increases dramatically as the formula length increases: already by length 3, 97% of concepts are unique, and concepts are all unique by length 10. Our explanations thus reveal significant specialization in neuron function (vs. NetDissect [5]). Table S2 shows the most common repeated concepts for each maximum formula lengths. A.2 NLI Similarly, Figure S1 (right) plots the number of times each unique concept appears across the neurons of the NLI model, and Table S1 displays occurrence statistics. Like the Image Classification model, longer formula lengths reveal significantly more specialization in neuron function. Table S3 shows the most common repeated concepts for each maximum formula lengths. B Adversarial example sensitivity In Figure S2 we vary the size and position of subimages for the copy-paste examples (note this analysis is less straightforward for examples like non-blue water). Sensitivity depends on the specific example. In general, if the sub-image is too small (left), the original class prevails; otherwise, the igloo →clean room example is quite reliable, while the street →fire escape example is less so.

Table S2: Up to the 10 most repeated concepts in ResNet-18 conv4 by length N. At N = 5 there is only 1 non-unique concept. For a full list see the code. N Concept # pool table house corridor cockpit bed bakery shop bathroom alley airport terminal car pillow OR (bed AND bedroom) sink OR toilet OR bathtub auditorium OR movie theater OR conference center sink OR toilet OR countertop pool table OR arcade machine OR slot machine pool table OR golf course OR fairway greenhouse OR vegetable garden OR herb garden water OR river AND (NOT blue) living room AND (sofa OR cushion) street AND sky AND white auditorium OR indoor theater OR conference center OR movie theater OR silver screen

Table S3: Up to 10 of the most repeated concepts in our probed NLI baseline model by length N. At N = 3 there are only 9 non-unique concepts; at N = 5 there are only 3 non-unique concepts. For a full list see the code. NLI N Concept Count pre:NN hyp:NN hyp:IN overlap-75% hyp:VBG hyp:in hyp:. hyp:sitting hyp:DT hyp:for pre:NN AND (NOT overlap-50%) AND (not hyp:outside) pre:NN AND (NOT hyp:for) AND (NOT hyp:VB) (NOT hyp:sleeping) AND (pre:NN OR hyp:NNS) hyp:NN AND (NOT overlap-50%) AND (NOT hyp:outside) hyp:for OR hyp:PRP$ OR hyp:to hyp:NN AND (NOT overlap-50%) AND (NOT hyp:there) pre:NN AND (NOT overlap-75%) AND (NOT hyp:outside) pre:NN AND (NOT hyp:for) AND (NOT hyp:PRP$) hyp:eating OR (hyp:IN AND (NOT overlap-50%)) hyp:NNP OR ((NOT hyp:EX) AND (hyp:IN OR hyp:PRP$ OR hyp:to)) (NOT hyp:for) AND (NOT hyp:PRP) AND (overlap-50% OR (pre:NN AND (NOT hyp:PRP$))) pre:NN AND (NOT overlap-50%) AND (NOT hyp:outside) AND (NOT hyp:EX) AND (NOT hyp:outdoors)

(b) corridor + igloo = clean room (c) forest path + laundry machines = viaduct (a) street + cradle = fire escape Figure S2: Varying the size and position of pasted sub-images for the vision copy-paste adversarial examples. Green: prediction changes to intended adversarial class; yellow: prediction changes to a different class (e.g. aqueduct for the bottom row); red = no change.

C
Additional image classification examples
Examples are not cherry picked; we enumerate neurons 0–39. 8QLWNGZKECNCPFRGTEGRVWCNDCTUUWTHCEGU /HQJWK ΖR8 TGEGRVKQP /HQJWK ΖR8

TGEGRVKQP14YQTMUWTHCEG14DCT
/HQJWK ΖR8

TGEGRVKQP14YQTMUWTHCEG
14DCT14VKEMGVEQWPVGT14DWVVQPRCPGN#0& FGUM#0& 016VCDNG#0& 016JQOGQHHKEG#0& DQVVNG#0& 016FTCYGT 8QLWNGZKECNCPFRGTEGRVWCNYKPFQYUUJGNXGU /HQJWK ΖR8 UJQRYKPFQY /HQJWK ΖR8

UJQRYKPFQY14RCPVT[14NKSWQT
UVQTGQWVFQQT
/HQJWK ΖR8

UJQRYKPFQY14RCPVT[14
NKSWQTUVQTGQWVFQQT14UJQRHTQPV14VQ[UJQR14IKHV
UJQR14EQPXGPKGPEGUVQTGQWVFQQT14RWDQWVFQQT14
VTCFGPCOG14UJQGUJQR
8QLWNGZKECNCPFRGTEGRVWCNKUNCPFUITCUUYCVGT /HQJWK ΖR8 UGC /HQJWK ΖR8

UGC14OCTUJ14NCMG
/HQJWK ΖR8

UGC14OCTUJ14NCMG14
KUNCPF#0&
016QEGCP14DC[QW14IQNHEQWTUG#0&

016VTGG14DQI14YCVGTKPIJQNG 8QLWNGZKECNCPFRGTEGRVWCNUETGGPU /HQJWK ΖR8 CWFKVQTKWO /HQJWK ΖR8

CWFKVQTKWO14OQXKGVJGCVGTKPFQQT
14VJGCVGTKPFQQTRTQEGPKWO /HQJWK ΖR8

CWFKVQTKWO14OQXKGVJGCVGT
KPFQQT14VJGCVGTKPFQQTRTQEGPKWO14UKNXGTUETGGP
14EQPHGTGPEGEGPVGT#0& 016EGKNKPI14DNCEMDQCTF #0& 016HNQQT14NGEVWTGTQQO#0& 016EGKNKPI 8QLWRQN[UGOCPVKEEQNWOPUEJCPFGNKGTU /HQJWK ΖR8 EQWTVJQWUG /HQJWK ΖR8

EQWTVJQWUG14VJTQPGTQQO14
DCNNTQQO
/HQJWK ΖR8

EQWTVJQWUG14VJTQPGTQQO
14EJCPFGNKGT14EQNWOP14DCNNTQQO14DCPFUVCPF14 GODCUU[#0& 016NKXKPITQQO#0& 016RQQNTQQOJQOG #0& 016EQWTVTQQO 8QLWRGTEGRVWCNQPN[FGDTKU /HQJWK ΖR8 UJGNH /HQJWK ΖR8

UNWO14VQKNGV14RCPVT[
/HQJWK ΖR8

UNWO14VQKNGV14RCPVT[
14TWDDKUJ14DC\CCTQWVFQQT14DWEMGV14YCUJGT14 RNC[VJKPI14YQTMUJQR#0& 016OCTMGVQWVFQQT 8QLWNGZKECNCPFRGTEGRVWCNFQOGU /HQJWK ΖR8 IC\GDQGZVGTKQT /HQJWK ΖR8

IC\GDQGZVGTKQT14VGPV14FQOG
/HQJWK ΖR8

IC\GDQGZVGTKQT14VGPV14
FQOG14DKIVQR14JWV14KUNCPF14DWVVG14
OCWUQNGWO14ITGGPJQWUG14DCPFUVCPF
8QLWNGZKECNCPFRGTEGRVWCNÕGNFUQHRNCPVU /HQJWK ΖR8 XKPG[CTF /HQJWK ΖR8

XKPG[CTF14QTEJCTF14EQTPHKGNF
/HQJWK ΖR8

XKPG[CTF14QTEJCTF14EQTP
HKGNF14XKPG[CTF#0&
016JGFIG

8QLWNGZKECNCPFRGTEGRVWCNRNCPVU /HQJWK ΖR8 ITGGPJQWUGKPFQQT /HQJWK ΖR8

ITGGPJQWUGKPFQQT14ITGGPJQWUG14
XGIGVCDNGICTFGP
/HQJWK ΖR8

ITGGPJQWUGKPFQQT14
ITGGPJQWUG14XGIGVCDNGICTFGP14XKPG[CTF14NGCXGU
14HNQTKUVUJQRKPFQQT14EQTPHKGNF14NGCH#0& HKGNF14XGIGVCDNGICTFGP 8QLWRQN[UGOCPVKEITCUUDCNNUQVJGT /HQJWK ΖR8 ITCUU /HQJWK ΖR8

DCNNRKV14RNC[VJKPI14
MKPFGTICTFGPENCUUTQQO
/HQJWK ΖR8

DCNNRKV14RNC[VJKPI14
MKPFGTICTFGPENCUUTQQO14HTWKV14FC[ECTGEGPVGT14
NCMGCTVKHKEKCN#0&
016YCVGT#0& 016RCKPVKPI #0& 016RGFGUVCN#0& 016HGPEG 8QLWRQN[UGOCPVKEOQWPVCKPUJKIJYC[ /HQJWK ΖR8 JKIJYC[ /HQJWK ΖR8

JKIJYC[14HKGNFEWNVKXCVGF#0&

016UM[ /HQJWK ΖR8

JKIJYC[14HKGNFEWNVKXCVGF
#0& 016UM[14YJGCVHKGNF14FGUGTVCPF#0& UM[14HKGNFTQCF#0& 016UM[14OQWPVCKPTQCF #0& 016GCTVJ 8QLWRQN[UGOCPVKERGQRNGQVJGTU /HQJWK ΖR8 RGTUQP /HQJWK ΖR8

RGTUQP14DQQVJKPFQQT#0&
CTVUVWFKQ
/HQJWK ΖR8

RGTUQP#0&
016RKPM14 DQQVJKPFQQT#0& 016CTVUVWFKQ#0& 016JGCF14 OCTMGVKPFQQT14DQQVJKPFQQT14VQTUQ#0& EQPHGTGPEGEGPVGT#0& 016HKTGUVCVKQP 8QLWRQN[UGOCPVKEFKPKPITQQOUÕTGGUECRGUQVJGTU /HQJWK ΖR8 FKPKPITQQO /HQJWK ΖR8

FKPKPITQQO#0&VCDNG14HKTG
GUECRG
/HQJWK ΖR8

FKPKPITQQO#0&VCDNG14
HKTGGUECRG14ECVCEQOD14UJGNVGT14VJTQPGTQQO14
CNVCT14CNVCTRKGEG14HKTGGUECRG#0&
016EJCKT 8QLWRQN[UGOCPVKEKUNCPFUECPQRKGUQVJGTU /HQJWK ΖR8 KUNGV /HQJWK ΖR8

KUNGV14ECXGTPKPFQQT14ECPQR[
/HQJWK ΖR8

KUNGV14ECXGTPKPFQQT14
ECPQR[14TQRGDTKFIG14ECTQWUGN14ECVCEQOD14
DGFEJCODGT14CNVCTRKGEG14PKEJG14DC[QW
8QLWRGTEGRVWCNQPN[HGPEGUJQTK\QPVCNNKPGU /HQJWK ΖR8 DQZKPITKPI /HQJWK ΖR8

DQZKPITKPI14EQTTCN14DNGCEJGTU
KPFQQT
/HQJWK ΖR8

DQZKPITKPI14EQTTCN14
DNGCEJGTUKPFQQT14HGPEG14OKNKVCT[JWV14
YTGUVNKPITKPIKPFQQT14DCMGT[MKVEJGP14DCTP[CTF
14RCTMKPIICTCIGQWVFQQT14JQTUG 8QLWRGTEGRVWCNQPN[DGFU /HQJWK ΖR8 QRGTCVKPITQQO /HQJWK ΖR8

QRGTCVKPITQQO14JQURKVCNTQQO14
ETCFNG
/HQJWK ΖR8

QRGTCVKPITQQO14JQURKVCN
TQQO14ETCFNG14FGPVKUVUQHHKEG#0&
016UKPM#0&

016EJGUVQHFTCYGTU14QRGTCVKPITQQO#0& FTCYGT#0& 016HQQVDQCTF

8QLWRQN[UGOCPVKEI[OUYKPFOKNNUQVJGT /HQJWK ΖR8 KEGUMCVKPITKPMKPFQQT /HQJWK ΖR8

KEGUMCVKPITKPMKPFQQT14
DCUMGVDCNNEQWTVKPFQQT14OCTVKCNCTVUI[O
/HQJWK ΖR8

KEGUMCVKPITKPMKPFQQT14
DCUMGVDCNNEQWTVKPFQQT14OCTVKCNCTVUI[O14
YKPFOKNN14JCPICTKPFQQT14DQZKPITKPI14YTGUVNKPI
TKPIKPFQQT14HKTGGUECRG14DCFOKPVQPEQWTVKPFQQT
14UWDYC[UVCVKQPEQTTKFQT 8QLWRGTEGRVWCNQPN[ÖCVCTGCU /HQJWK ΖR8 CWFKVQTKWO /HQJWK ΖR8

CWFKVQTKWO14EQPHGTGPEGEGPVGT14
OQXKGVJGCVGTKPFQQT
/HQJWK ΖR8

CWFKVQTKWO14EQPHGTGPEG
EGPVGT14OQXKGVJGCVGTKPFQQT14VJGCVGTKPFQQT
RTQEGPKWO14UKNXGTUETGGP14EQWTVTQQO#0&
DGPEJ#0&
016RGFGUVCN14CWFKVQTKWO#0& UYKXGNEJCKT 8QLWRQN[UGOCPVKETQEMUHQTGUVUQVJGT /HQJWK ΖR8 DCFNCPFU /HQJWK ΖR8

DCFNCPFU14HQTGUVPGGFNGNGCH14
UNQVOCEJKPG
/HQJWK ΖR8

DCFNCPFU14HQTGUV
PGGFNGNGCH14UNQVOCEJKPG14LWPM[CTF14CTECFG
OCEJKPG14EQY14UGOKFGUGTVITQWPF14CPKOCN14ECT
KPVGTKQTDCEMUGCV#0&
016ITGGP 8QLWNGZKECNCPFRGTEGRVWCNECUGU /HQJWK ΖR8 DCMGT[JQR /HQJWK ΖR8

DCMGT[JQR14ECUG#0&
UWRGTOCTMGV
/HQJWK ΖR8

DCMGT[JQR14ECUG14HQQF
#0& 016UWRGTOCTMGV14DCMGT[MKVEJGP14DWVEJGTU UJQR14KEGETGCORCTNQT14KUNCPF#0& 016MKVEJGP #0& 016ECDKPGV 8QLWNGZKECNCPFRGTEGRVWCNJQWUGUFGEMU /HQJWK ΖR8 JQWUG /HQJWK ΖR8

JQWUG14OQVGN14\GPICTFGP
/HQJWK ΖR8

JQWUG14OQVGN14\GP
ICTFGP14JWPVKPINQFIGQWVFQQT14NKFQFGEMQWVFQQT
#0& 016JQWUG14UVWFGPVTGUKFGPEG14UYKOOKPIRQQN KPFQQT14DCTP[CTF#0& 016DCTP 8QLWRQN[UGOCPVKEDQQMECUGUÕTGUVCVKQPU /HQJWK ΖR8 DQQMECUG /HQJWK ΖR8

DQQMECUG14HKTGUVCVKQP14DQQM
/HQJWK ΖR8

DQQMECUG14HKTGUVCVKQP14
DQQM14XKFGQUVQTG14ICTCIGFQQT14NKDTCT[KPFQQT
#0& 016CTEJKXG14XKFGQU14EQPXGPKGPEGUVQTG KPFQQT14GZJKDKVQT 8QLWNGZKECNCPFRGTEGRVWCNDTKFIGURQUUKDN[QXGTYCVGT /HQJWK ΖR8 TKXGT /HQJWK ΖR8

TKXGT14DTKFIG14TQRGDTKFIG
/HQJWK ΖR8

TKXGT14DTKFIG14TQRG
DTKFIG14ETGGM14OQWPVCKPRCVJ14CSWGFWEV14
IWNEJ14UCPFDCT14HQQVDTKFIG#0&
016ECPCN PCVWTCN 8QLWRGTEGRVWCNQPN[XGTVKECNRGTURGEVKXGNKPGU /HQJWK ΖR8 MKVEJGP /HQJWK ΖR8

[QWVJJQUVGN14UVQXG14ICNNG[ /HQJWK ΖR8

[QWVJJQUVGN14UVQXG14 ICNNG[14OKETQYCXG14YQTMUWTHCEG14VGNGRJQPG DQQVJ14EWDKENGQHHKEG14MKVEJGPGVVG14GZJCWUV JQQF#0& 016FTCYGT

8QLWRQN[UGOCPVKEDGFUÕTGRNCEGUQVJGT /HQJWK ΖR8 HKTGRNCEG /HQJWK ΖR8

HKTGRNCEG14DWHHGV14RWNRKV
/HQJWK ΖR8

HKTGRNCEG14DWHHGV14
RWNRKV14OKETQYCXG#0&
016RQQNTQQOJQOG#0& YGVDCT#0& 016RCPG#0& 016FKPGVVGJQOG#0&

016EJWTEJKPFQQT14OKETQYCXG 8QLWRGTEGRVWCNQPN[GORV[EQTTKFQTU /HQJWK ΖR8 EQTTKFQT /HQJWK ΖR8

EQTTKFQT14UCWPC14GNGXCVQT
/HQJWK ΖR8

EQTTKFQT14UCWPC14
GNGXCVQT14DCUGOGPV14HKTGGUECRG14GNGXCVQTFQQT
14ECTIQEQPVCKPGTKPVGTKQT14GNGXCVQTHTGKIJV GNGXCVQT#0& 016FQQTHTCOG14EQTTKFQT 8QLWNGZKECNCPFRGTEGRVWCNCSWGFWEVU /HQJWK ΖR8 CSWGFWEV /HQJWK ΖR8

CSWGFWEV14XKCFWEV14ENQKUVGT
KPFQQT
/HQJWK ΖR8

CSWGFWEV14XKCFWEV14
ENQKUVGTKPFQQT14DCPFUVCPF14CTEJ14CSWGFWEV14
XKCFWEV14YCVGTVQYGT14CTECFG14CTECFGU
8QLWRGTEGRVWCNQPN[FQOGNKMGVJKPIU /HQJWK ΖR8 EQEMRKV /HQJWK ΖR8

EQEMRKV14YCXG14XKCFWEV
/HQJWK ΖR8

EQEMRKV14YCXG14XKCFWEV
14JQXGN14VGPV14FCO14HQWPVCKP14KEG14 FQNOGP14XKCFWEV 8QLWNGZKECNCPFRGTEGRVWCNOGFKVGTTCPGCPJQWUGU /HQJWK ΖR8 CNNG[ /HQJWK ΖR8

OGFKPC14MCUDCJ14CNNG[
/HQJWK ΖR8

OGFKPC14MCUDCJ14CNNG[#0&
DWKNFKPI14MCUDCJ14OGFKPC#0&
016TCKNKPI 8QLWNGZKECNCPFRGTEGRVWCNJQWUGHCECFGU /HQJWK ΖR8 JQWUG /HQJWK ΖR8

JQWUG14RQTEJ14VQYPJQWUG
/HQJWK ΖR8

JQWUG#0&
016DWKNFKPI HCECFG14RQTEJ14VQYPJQWUG14KPPQWVFQQT#0&

016RNCPV#0& 016CNNG[#0& 016FCEJC#0& UVCKTU#0& 016IGPGTCNUVQTGQWVFQQT 8QLWNGZKECNCPFRGTEGRVWCNRQTEJGU /HQJWK ΖR8 DCNEQP[KPVGTKQT /HQJWK ΖR8

DCNEQP[KPVGTKQT14FKPGVVGJQOG
14EQPVTQNVQYGTKPFQQT /HQJWK ΖR8

DCNEQP[KPVGTKQT14FKPGVVG
JQOG14EQPVTQNVQYGTKPFQQT#0&
016FQQT#0& EWTVCKP#0& 016CTOEJCKT 8QLWRQN[UGOCPVKERQQNVCDNGUQVJGTU /HQJWK ΖR8 RQQNVCDNG /HQJWK ΖR8

RQQNVCDNG14CTECFGOCEJKPG14
VGNGXKUKQPECOGTC
/HQJWK ΖR8

RQQNVCDNG14CTECFGOCEJKPG
14VGNGXKUKQPECOGTC14VCDNGVGPPKU#0& VGNGXKUKQPUVWFKQ#0& 016YGVDCT#0& 016OWUKE UVWFKQ

8QLWRGTEGRVWCNQPN[TGFVJKPIU /HQJWK ΖR8 TGF /HQJWK ΖR8

HKTGUVCVKQP14DWNNTKPI14DQZKPI
TKPI
/HQJWK ΖR8

HKTGUVCVKQP14DWNNTKPI14
DQZKPITKPI14VJTQPGTQQO14VGNGRJQPGDQQVJ14DKI
VQR14TKPI14LQUUJQWUG14CWVQDWU#0&
ITCPFUVCPF
8QLWNGZKECNCPFRGTEGRVWCNNCPFUECRGUJQTK\QPU /HQJWK ΖR8 DCFNCPFU /HQJWK ΖR8

DCFNCPFU14FGUGTVCPF14QCUKU
/HQJWK ΖR8

DCFNCPFU14FGUGTVCPF14
QCUKU14JQQFQQ14DWNNFQ\GT14ECP[QP14FCO#0&

016TQEM14DCFNCPFU#0& 016VTGG 8QLWRQN[UGOCPVKEDGFUCPFUJGNXGU /HQJWK ΖR8 DGF /HQJWK ΖR8

EJKNFUTQQO14FQTOTQQO14[QWVJ
JQUVGN
/HQJWK ΖR8

EJKNFUTQQO14FQTOTQQO14
[QWVJJQUVGN14EWUJKQP14RCPVT[14RKNNQY#0& YCTFTQDG#0& 016FQQT#0& 016ECTRGV#0& CVVKE 8QLWRQN[UGOCPVKEYCVGTQVJGTUVTWEVWTGU /HQJWK ΖR8 DGCEJ /HQJWK ΖR8

DGCEJ14VGPV14ECTCXCP
/HQJWK ΖR8

DGCEJ14VGPV14ECTCXCP
14JQXGN14DC[QW14OCPWHCEVWTGFJQOG14YCVGTKPI JQNG14QCUKU14GZECXCVKQP14LWPM[CTF 8QLWRGTEGRVWCNQPN[EQORNGZYJKVGUVTWEVWTGU /HQJWK ΖR8 DQCV /HQJWK ΖR8

DQCV14UJKR14CKTETCHVECTTKGT
/HQJWK ΖR8

DQCV14UJKR14CKTETCHV
ECTTKGT14NKIJVJQWUG14ECPPQP14YQTMUJQR14RKGT
14TQNNGTEQCUVGT14YCVGTVQYGT14FCO 8QLWRGTEGRVWCNQPN[GORV[JCNNUTQQOU /HQJWK ΖR8 EQTTKFQT /HQJWK ΖR8

CKTRNCPGECDKP14UWDYC[KPVGTKQT
14DGTVJ /HQJWK ΖR8

CKTRNCPGECDKP14UWDYC[
KPVGTKQT14DGTVJ14QRGTCVKPITQQO14JQURKVCNTQQO
14I[OPCUKWOKPFQQT14UYKXGNEJCKT#0& EQPHGTGPEGTQQO14RKNQVJQWUGKPFQQT#0& 016FGUM 8QLWRGTEGRVWCNQPN[VJKPIUQPITCUU /HQJWK ΖR8 NKIJVJQWUG /HQJWK ΖR8

NKIJVJQWUG14DWNNTKPI14DCVVGTU
DQZ
/HQJWK ΖR8

NKIJVJQWUG14DWNNTKPI14
DCVVGTUDQZ14HCKTYC[14YCVGTVQYGT14RNCPG14
RKVEJ14DCUGDCNNHKGNF#0&
016UM[14NKIJVJQWUG 8QLWRGTEGRVWCNQPN[ÖCVUWTHCEGU /HQJWK ΖR8 DGF /HQJWK ΖR8

RQQNVCDNG14RKNNQY14UYKOOKPI
RQQN
/HQJWK ΖR8

RQQNVCDNG14RKNNQY14
UYKOOKPIRQQN14EWUJKQP14JQVGNQWVFQQT#0&
DNCEM#0&
016UYKOOKPIRQQNKPFQQT14GKFGTFQYP #0& 016DNCEM14RKNNQY D Additional NLI examples Examples are not cherry picked; we enumerate the first 25 neurons that fire reliably (i.e. at least 500 times across the validation dataset), skipping those already illustrated in the main paper.

7PKV

016QXGTNCR#0&RTG00#0& 016J[R8$#0& 016J[RQWVUKFG#0& 016J[RPGCT áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH CYQOCPFTGUUGFKPCDNWGNQPIUNGGXGFUJKTVCPFYGCTKPICJCKTPGV +\S VJGYQOCPKUPCMGFCPFCNQPGKPVJGDCVJTQQO $EV 6TWG 2TGF FRQWUD FRQWUD 3UH VYQOGPCTGQPCEJGTT[RKEMGTRTQEGGFKPIVQRGTHQTOYQTMCVCEQPUVTWEVKQPUKVG +\S VYQOGPFTKXKPIKPCVTWEMFQYPCPGORV[JKIJYC[ $EV 6TWG 2TGF FRQWUD FRQWUD 3UH VJGUGVYQRQQFNGUQPGDNCEMCPFQPGDTQYPCTGRNC[KPI +\S VJGECVUCTGDTQYPCPFTGF $EV 6TWG 2TGF FRQWUD FRQWUD 7PKV

016QXGTNCR#0&RTG00#0& 016J[RRGQRNG#0& 016J[R':14J[RVCNN áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH COCPKPCDNWGJGNOGVLWORKPIQàQHCJKNNQPCFKTVDKMG +\S VJGOCPKUCRTQHGUUKQPCNCVJNGVG $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH COCPUVCPFKPIKPHTQPVQHCENCUUQHCUKCPUVWFGPVUJQNFKPICRKEVWTGQHUCPVCENCWU +\S CVCNNJWOCPUVCPFKPI $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH CIKTNRTGRCTGUJGTUGNHHQTVJGUYKOOGGV +\S VJGIKTNJCUUYCODGHQTG $EV 6TWG 2TGF HQWDLO QHXWUDO 7PKV

J[RHQT14J[RVQ14J[RVCNN14J[RVJGKT#0&
016J[RPGZV áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH COCPKUFQKPIVTKEMUQPCUMCVGDQCTF +\S CVCNNJWOCPFQKPIVTKEMU $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH CIW[QPKPNKPGUMCVGUYKVJCYJKVGJCVKUQPC[GNNQYTCKN +\S VJGIW[QPKPNKPGUMCVGUKUVT[KPIVQKORTGUUJKUIKTNHTKGPF $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH CIGPVNGOCPKPCUVTKRGFUJKTVIGUVWTKPIYKVJCUVKEMNKMGQDLGEVKPJKUJCPFYJKNGRCUUGTUD[UVCTGCVJKO +\S CIGPVNGOCPKPCUVTKRGFUJKTVLQ[QWUN[IGUVWTKPI $EV 6TWG 2TGF QHXWUDO QHXWUDO 7PKV

016J[RYGCTKPI#0&RTG00#0& 016J[RUNGGRKPI#0& 016J[RUKVVKPI#0& 016J[RGCVKPI áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH CYQOCPYGCTKPICTGFUECTHTCKUGUJGTJCPFCUUJGYCNMUKPCRCTCFG +\S CYQOCPTCKUGUJGTJCPFCUUJGYCNMUKPCRCTCFGHQTUVRCVTKEM UFC[ $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH CIW[QPKPNKPGUMCVGUYKVJCYJKVGJCVKUQPC[GNNQYTCKN +\S VJGIW[QPKPNKPGUMCVGUKUVT[KPIVQKORTGUUJKUIKTNHTKGPF $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH VJTGGOGPQPGRGFCNKPIYJKNGRNC[KPIFTWOUQPGRNC[KPIRKCPQCPFQPGDQVJRGFCNKPICPFUVGGTKPIOQXGCV[RGQHOQDKNG DCPFFQYPCUVTGGV +\S VJTGGOGPCTGVT[KPIVQCVVTCEVCETQYFCPFVCMGVJGOVQCDCTYJGTGVJG[YKNNDGRNC[KPINCVGT $EV 6TWG 2TGF QHXWUDO QHXWUDO 7PKV

J[RKP14J[RPQDQF[14J[RUKVVKPI#0&
016QXGTNCR14J[RECV

áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH OCP[RGQRNGJCXGRCKPVGFHCEGUCVPKIJV +\S VJGRGQRNGCTGUYKOOKPIKPVJGQEGCPCVPQQP $EV 6TWG 2TGF FRQWUD FRQWUD 3UH COCPKUECTT[KPICEJKNFYJKNGJQNFKPICTGFCPFDNWGWODTGNNC +\S COCPKUUYKOOKPINCRUKPCRQQN $EV 6TWG 2TGF FRQWUD FRQWUD 3UH COCPYKVJCOWUVCEJGKURNC[KPIKEGJQEMG[YKVJUPQYKPVJGDCEMITQWPF +\S RGQRNGCTGUYKOOKPIKPVJGNCMG $EV 6TWG 2TGF FRQWUD FRQWUD 7PKV

016J[RVQ#0&RTG00#0& 016J[RHQT#0& 016QXGTNCR#0& 016J[RQWVFQQTU áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH C[QWPIOCPUOKNGUCPFRQKPVUCVUQOGVJKPIQàECOGTCYJKNGUVCPFKPIKPHTQPVQHCFKURNC[ +\S VJG[QWPIOCPKUHTQYPKPIYKVJJKUJCPFUKPJKURQEMGVU $EV 6TWG 2TGF FRQWUD FRQWUD 3UH CNKVVNGDQ[KPCDNWGUJKTVJQNFKPICVQ[ +\S DQ[FTGUUGFKPTGFNKIJVKPIVJKPIUQPÕTG $EV 6TWG 2TGF FRQWUD FRQWUD 3UH CUJGRJGTFDTGGFFQITWPPKPIQPVJGDGCEJ +\S CFQIKUCVJQOGUNGGRKPI $EV 6TWG 2TGF FRQWUD FRQWUD 7PKV

016QXGTNCR#0&RTG00#0& 016RTGHQT#0& 016J[RUKVVKPI#0& 016J[RYGCTKPI áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH CNKVVNGIKTNYKVJCJCVUKVUDGVYGGPCYQOCP UHGGVKPVJGUCPFKPHTQPVQHCRCKTQHEQNQTHWNVGPVU +\S VJGIKTNKUTGNCVGFVQVJGYQOCP $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH VYQIKTNUCTGUKVVKPIQWVUKFGQPVJGITQWPFKPHTQPVQHCNCMG +\S VYQIKTNUYCKVKPIHQTDWVVGTÖKGU $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH VJTGGJQEMG[RNC[GTUCTGKPVJGOKFFNGQHCRNC[ +\S VJGRNC[GTUCTGRNC[KPIHQTVJGEJCORKQPUJKR $EV 6TWG 2TGF QHXWUDO QHXWUDO 7PKV

016QXGTNCR#0& J[RKP14J[RTWPPKPI14J[RUYKOOKPI14J[RTKFKPI áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH CYQOCPYGCTKPICFTGUUYJKNGUKVVKPIFQYPRNC[KPICOWUKECNKPUVTWOGPVCPFUKPIKPIKPVQCOKETQRJQPG +\S VJGYQOCPKUUYKOOKPIKPVJGOKFFNGQHVJGQEGCPD[JGTUGNH $EV 6TWG 2TGF FRQWUD FRQWUD 3UH COCPYKVJCOWUVCEJGKURNC[KPIKEGJQEMG[YKVJUPQYKPVJGDCEMITQWPF +\S RGQRNGCTGUYKOOKPIKPVJGNCMG $EV 6TWG 2TGF FRQWUD FRQWUD 3UH RGQRNGYCNMKPIVJTQWIJFKTV +\S RGQRNGCTGUYKOOKPI $EV 6TWG 2TGF FRQWUD FRQWUD 7PKV

016QXGTNCR#0&J[R00#0& 016J[RQWVUKFG14J[RUNGGRKPI#0& 016J[RPGCT áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH VYQOGPCTGQPCEJGTT[RKEMGTRTQEGGFKPIVQRGTHQTOYQTMCVCEQPUVTWEVKQPUKVG +\S VYQOGPFTKXKPIKPCVTWEMFQYPCPGORV[JKIJYC[ $EV 6TWG 2TGF FRQWUD FRQWUD 3UH CYQOCPFTGUUGFKPCDNWGNQPIUNGGXGFUJKTVCPFYGCTKPICJCKTPGV

+\S VJGYQOCPKUPCMGFCPFCNQPGKPVJGDCVJTQQO $EV 6TWG 2TGF FRQWUD FRQWUD 3UH CDQ[KPCTGFUJKTVCPFCDQ[KPC[GNNQYUJKTVCTGLWORKPIQPCVTCORQNKPGQWVUKFG +\S VJGDQ[UCTGCUNGGR $EV 6TWG 2TGF FRQWUD FRQWUD 7PKV

016RTGDNWG#0& J[R#0&J[R00#0& 016J[RVJGTG#0& 016J[RQWVUKFG áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH COCPKPCTGFJCVCPFUJKTVYKVJITC[UJQTVUCVVGORVUVQFQVJGURNKVU +\S VJGOCPJCUCDNWGJCV $EV 6TWG 2TGF FRQWUD FRQWUD 3UH RGQRNGYCNMKPIFQYPCDWU[EKV[UVTGGVKPVJGYKPVGT +\S RGQRNGCTGTWPPKPIFQYPCDWU[EKV[UVTGGVKPUWOOGT $EV 6TWG 2TGF FRQWUD FRQWUD 3UH RQNKEGQÞEGTCPFJKUOQVQTE[ENGKPCETQYFQHRGQRNGCVCRTQVGUV +\S CRQNKEGQÞEGTKUTKFKPICWPKEQTPKPHTQPVQHCETQYF $EV 6TWG 2TGF FRQWUD FRQWUD 7PKV

J[RHQT14J[RVQ#0&J[R14J[RCUNGGR14J[RUCF
áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH CRCNGFQITWPUFQYPCRCVJ +\S CFQIKUTWPPKPIVQYCTFUJKUQYPGT $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH COCPKPCDNCEMCPFDNWGLCEMGVCPFCYJKVGJGNOGVUMKKPIFQYPCJKNNUYKHVN[ +\S COCPIQGUFQYPVJGUMKJKNNUYKHVN[DGECWUGJGKUCPGZRGTV $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH CYQOCPYGCTKPICTGFUECTHTCKUGUJGTJCPFCUUJGYCNMUKPCRCTCFG +\S CYQOCPTCKUGUJGTJCPFCUUJGYCNMUKPCRCTCFGHQTUVRCVTKEM UFC[ $EV 6TWG 2TGF QHXWUDO QHXWUDO 7PKV

016QXGTNCR#0&J[R+014RTGUKVVKPI14RTGYCVGT#0& 016J[RVJGTG áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH COQVJGTCPFJGTVYQEJKNFTGPUKVFQYPVQTGUV +\S VJTGGRGQRNGCTGTWPPKPICTQWPF $EV 6TWG 2TGF FRQWUD FRQWUD 3UH CITQWRQHRGQRNGUKVVKPIKPCITCUU[CTGCWPFGTCRKPMCPFYJKVGDNQUUQOKPIVTGG +\S RGQRNGCTGTWPPKPIKPCITCUU[CTGC $EV 6TWG 2TGF FRQWUD FRQWUD 3UH RGQRNGUKVVKPIKPCDQCVTQYKPIKPCNCTIGDQF[QHYCVGTUWTTQWPFGFD[ITGGPGT[ +\S VJGRGQRNGUVCPFKPIKPCVTCKP $EV 6TWG 2TGF FRQWUD FRQWUD 7PKV

016QXGTNCR#0& J[RKP14J[RQP14J[RUNGGRKPI14J[RGCVKPI áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH CIKTNCPFVYQDQ[UCTGRNC[KPIKPYCVGT +\S VJGEJKNFTGPCTGGCVKPIFKPPGTCVCTGUVCWTCPV $EV 6TWG 2TGF FRQWUD FRQWUD 3UH YJKNGUQOGRGQRNGNQQMKPVJGDCTPQVJGTUYCNMQPVJGDTKFIGCPFUQOGCTGGPLQ[KPIEQQNKPIQàKPVJGYCVGTD[VJGDGCEJ +\S VJGRGQRNGCTGIQKPIKPVJGDCTPVQUGGVJGJQTUG $EV 6TWG 2TGF QHXWUDO FRQWUD 3UH DTQYPFQITWPPKPIVJTQWIJUJCNNQYYCVGT +\S CFQIKUUNGGRKPIQPCDNCPMGV $EV 6TWG 2TGF FRQWUD FRQWUD

7PKV

J[RVJGKT14QXGTNCR#0&J[R+014J[RHTKGPF#0&J[R
áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH CFTGUUGFWRYQOCPYCNMKPIPGZVVQCUVQTGCVPKIJV +\S CFTGUUGFWRYQOCPKUYCNMKPIPGZVVQCRJCTOCE[CVPKIJV $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH COCPKPCDNWGUJKTVMJCMKUJQTVUDCNNECRCPFYJKVGUQEMUCPFNQCHGTUYCNMKPIDGJKPFCITQWRQHRGQRNGYCNMKPIFQYPCUVQPG YCNMYC[YKVJCYCVGTDQVVNGKPJKUNGHVJCPF +\S COCPKPCDNWGUJKTVMJCMKUJQTVUDCNNECRCPFDNWGUQEMUCPFNQCHGTUYCNMKPIDGJKPFCITQWRQHRGQRNGYCNMKPIFQYPCUVQPG YCNMYC[YKVJCYCVGTDQVVNGKPJKUNGHVJCPF $EV 6TWG 2TGF FRQWUD FRQWUD 3UH COCPKUUVCPFKPIKPEQEQPWVUYJKNGVT[KPIVQQRGPQPG +\S CUCFOCPKUUVCPFKPIKPEQEQPWVUYJKNGVT[KPIVQQRGPQPG $EV 6TWG 2TGF QHXWUDO QHXWUDO 7PKV

016J[R242#0&RTG#0& 016J[R8$#0& 016J[R242#0& 016J[RKP áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH C[QWVJKUMKEMKPICUQEEGTDCNNKPCPGORV[DTKEMCTGC +\S CJWOCPMKEMKPI $EV 6TWG 2TGF HQWDLO HQWDLO 3UH CDCPFQHRGQRNGRNC[KPIDTCUUKPUVTWOGPVUKURGTHQTOKPIQWVUKFG +\S CITQWRQHRGQRNGJCXGKPUVTWOGPVU $EV 6TWG 2TGF HQWDLO HQWDLO 3UH VJTGGJKMGTUCTGJKMKPIKPCOQWPVCKPÕNNGFYKVJVTGGUCPFUPQY +\S RGQRNGYGTGQPITCUU $EV 6TWG 2TGF WPMPQYP HQWDLO 7PKV

016QXGTNCR#0&J[R&6#0& 016J[RQWVUKFG#0& 016J[RJCU#0& 016J[RPGCT áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH UGXGTCNRGQRNGRTGRCTGVJGKTUVCNNUVJCVEQPUKUVQHÕUJXGIGVCDNGUCPFHTWKVUHQTVJGRWDNKEG[G +\S VYQOGPUKVKPCVTWEM $EV 6TWG 2TGF FRQWUD FRQWUD 3UH QWVFQQTUKPHTQPVQHCETQYFCOCPRNC[UCPKPUVTWOGPVD[DNQYKPIKPVQRKRGUJGJQNFUWRVQJKUHCEG +\S COCPUKVVKPIQPVJGEQWEJTGCFKPICDQQM $EV 6TWG 2TGF FRQWUD FRQWUD 3UH DNWTT[RGQRNGYCNMKPIKPVJGEKV[CVPKIJV +\S UGXGPRGQRNGFCPEKPIKPCPKIJVENWD $EV 6TWG 2TGF FRQWUD FRQWUD 7PKV

016J[RHQT#0&RTG00#0& 016J[R8$#0& 016J[R24214QXGTNCR áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH VJGNCF[KPVJGTGFLCEMGVKUJGNRKPIVJGQVJGTNCF[FGEKFGYJCVVQDW[ +\S VJGTGCTGOWNVKRNGRGQRNGRTGUGPV $EV 6TWG 2TGF HQWDLO HQWDLO 3UH CURQTVUOCVEJKUVCMKPIRNCEGDGVYGGPQPGVGCOYGCTKPIVJGEQNQTUTGFCPFYJKVGCPFCPQVJGTVGCOURQTVKPIVJGEQNQTUDNCEM CPFDNWG +\S VJGVYQVGCOUCTGYGCTKPIFKàGTGPVEQNQTU $EV 6TWG 2TGF HQWDLO HQWDLO 3UH VYQOGPQPGYKVJCECOGTCCPFCPQVJGTYKVJJCKTENKRRGTUCTGJGNRKPICPQVJGTOCPKPMKVEJGP +\S VJTGGOGPCTGRKEVWTGF $EV 6TWG 2TGF HQWDLO HQWDLO

7PKV

016RTGCPF#0&J[R+014J[R242#0&J[R14J[R8$ áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH CUQEEGTICOGYKVJOWNVKRNGOCNGURNC[KPI +\S COGP UUQEEGTVGCOYKPPKPIVJGYQTNFEWR $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH COKNKVCT[ITQWRKPWPKHQTOUVCPFKPIVQIGVJGTYJKNGQPGQHVJGOIGVUVJGKTJCVCFLWUVGF +\S CFTKNNKPUVTWEVQTKUCFLWUVGFCUVWFGPVUJCVDGHQTGVJG[RTGHQTOCVCHWPGTCN $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH COCPKUPCXKICVKPICDQCV +\S COCPKUUVGGTKPICNCTIG[CEJVFQYPVJGNCMG $EV 6TWG 2TGF QHXWUDO QHXWUDO 7PKV

016J[R,,#0&QXGTNCR#0& 016J[R242#0& 016J[RVQ14J[RRGQRNG áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH GNGICPVN[FTGUUGFKPDNCEMCOCPCPFYQOCPGODTCEGKPFCPEG +\S VYQRGQRNGCTGFCPEKPI $EV 6TWG 2TGF HQWDLO HQWDLO 3UH VYQOGPQPDKE[ENGUEQORGVKPIKPCTCEG +\S RGQRNGCTGTKFKPIDKMGU $EV 6TWG 2TGF HQWDLO HQWDLO 3UH RGQRNGYCNMKPIVQCURGEKCNRNCEG +\S RGQRNGCTGYCNMKPI $EV 6TWG 2TGF HQWDLO HQWDLO 7PKV

J[RHQT14J[RVQ14J[RJQOG14J[RCHVGT14J[RVJGKT
áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH VQFFNGTYCNMKPICNQPIRCVJ +\S VQFFNGTKUYCNMKPIVQJKUOQO $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH WPKHQTOGFUEJQQNIKTNUCTGYCNMKPIVQIGVJGTQPVJGUVTGGV +\S VJGIKTNUCTGYCNMKPIJQOGHTQOUEJQQN $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH CRCNGFQITWPUFQYPCRCVJ +\S CFQIKUTWPPKPIVQYCTFUJKUQYPGT $EV 6TWG 2TGF QHXWUDO QHXWUDO 7PKV

J[RQWVFQQTU14J[RQWVUKFG14J[RPGCT14J[RVJGTG14J[RPQV
áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH OCPCPFCYQOCPYCNMKPIQPVJGUVTGGV +\S VJGTGCTGCVNGCUVVYQRGQRNGKPVJGRKEVWTG $EV 6TWG 2TGF HQWDLO HQWDLO 3UH VJTGGYQOGPCTGUKVVKPIQPCYJCTHCPFMKEMKPIVJGKTHGGVKPVJGYCVGT +\S OQTGVJCPQPGRGTUQPKUVQWEJKPICNKSWKF $EV 6TWG 2TGF HQWDLO HQWDLO 3UH CITQWRQHRGQRNGRNC[KPIIWKVCTUCPFUKPIKPI +\S VJGTGCTGUGXGTCNRGQRNGKPVJKURJQVQCPFVJG[CTGCNNOCMKPIOWUKE $EV 6TWG 2TGF HQWDLO HQWDLO 7PKV

J[RPQDQF[14QXGTNCR14J[RPQV14J[RPQ14J[RQPG
áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH CDCPFYJKEJKPENWFGUCPWRTKIJVDCUURNC[GTKURNC[KPIKPCVGPVKPHTQPVQHECPCFKCPÖCIU +\S VJGDCPFJCUPQDCUURNC[GT

$EV 6TWG 2TGF FRQWUD FRQWUD 3UH CDQ[YKVJCEQPEGTPGFNQQMKVJQNFKPIWRVYQPGYURCRGTUHGCVWTKPICJGCFNKPGCDQWVOWTFGT +\S CDQ[KUPQVJQNFKPICP[VJKPI $EV 6TWG 2TGF FRQWUD FRQWUD 3UH C[QWPIDQ[YGCTKPICTGFEQCVGCVUCEJQEQNCVGDCT +\S VJGDQ[JCUPQENQVJGUQP $EV 6TWG 2TGF FRQWUD FRQWUD 7PKV

016J[RVJGTG#0&J[R00#0& 016J[RUKVVKPI#0& 016J[RUVCPFKPI14J[R8$ áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH CITQWRQHRGQRNGYGCTKPIJCVUCPFWUKPIYCNMKPIUVKEMUCTGYCNMKPIVJTQWIJCYQQFGFCTGCQPCVTCKN +\S VJGVQWTKUVUCTGDGKPIIWKFGFQPVJGKTVTKR $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH CIGPVNGOCPKPCUVTKRGFUJKTVIGUVWTKPIYKVJCUVKEMNKMGQDLGEVKPJKUJCPFYJKNGRCUUGTUD[UVCTGCVJKO +\S CIGPVNGOCPKPCUVTKRGFUJKTVLQ[QWUN[IGUVWTKPI $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH COKFFNGCIGFOCPKPCITC[VUJKTVCPFDTQYPRCPVUUKVVKPIQPJKUDGFTGCFKPICÖ[GTNKMGRCRGT +\S JGKUTGCFKPICÖ[GTCDQWVCPGYLQDJGKUKPVGTGUVGFKP $EV 6TWG 2TGF QHXWUDO QHXWUDO 7PKV

J[R+0#0&QXGTNCR14J[RPQV14J[RPQ14J[RQPN[
áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH COCPKPCDNWGUJKTVMJCMKUJQTVUDCNNECRCPFYJKVGUQEMUCPFNQCHGTUYCNMKPIDGJKPFCITQWRQHRGQRNGYCNMKPIFQYPCUVQPG YCNMYC[YKVJCYCVGTDQVVNGKPJKUNGHVJCPF +\S COCPKPCDNWGUJKTVMJCMKUJQTVUDCNNECRCPFDNWGUQEMUCPFNQCHGTUYCNMKPIDGJKPFCITQWRQHRGQRNGYCNMKPIFQYPCUVQPG YCNMYC[YKVJCYCVGTDQVVNGKPJKUNGHVJCPF $EV 6TWG 2TGF FRQWUD FRQWUD 3UH CDQ[YKVJCEQPEGTPGFNQQMKVJQNFKPIWRVYQPGYURCRGTUHGCVWTKPICJGCFNKPGCDQWVOWTFGT +\S CDQ[KUPQVJQNFKPICP[VJKPI $EV 6TWG 2TGF FRQWUD FRQWUD 3UH CFTGUUGFWRYQOCPYCNMKPIPGZVVQCUVQTGCVPKIJV +\S CFTGUUGFWRYQOCPKUYCNMKPIPGZVVQCRJCTOCE[CVPKIJV $EV 6TWG 2TGF QHXWUDO QHXWUDO 7PKV

J[R+014J[RVQ14J[R242#0&
016J[R':14J[R002 áQ7 Y

Y

Y

GPVCKN
PGWVTCN
EQPVTC
3UH VYQYQOGPYCNMKPIKPCPCTGCQH70- +\S VYQ70-YQTMGTUYCNMFQYPVJGUVTGGVQHVJGQPEGDGCWVKHWNUWDWTDCPPGKIJDQTJQQFUWTXG[KPIVJGFCOCIGHTQOVJGUVQTO $EV 6TWG 2TGF QHXWUDO QHXWUDO 3UH CITQWRQHMKFUCTGRNC[KPIQPCVKTGUYKPI +\S CITQWRQHFQIUCTGEJCUKPICFWEM $EV 6TWG 2TGF FRQWUD FRQWUD 3UH CYQOCPYCNMUD[CDTKEMDWKNFKPIVJCV UEQXGTGFYKVJITCÞVK +\S VJGYQOCP UUQPFTGYUQOGQHVJGITCÞVK $EV 6TWG 2TGF QHXWUDO QHXWUDO
