<!--
HOW TO ADD A LESSON
Start a new section with "# " and the title. Then these lines (any you skip get defaults):
  type: debugging   (or: lesson)
  date: Dec 2026
  read: 2 min read
  excerpt: one line shown on the card
  icon: ti-bug      (optional, any Tabler icon name)
Leave one blank line, then write the post. Blank lines separate paragraphs.
Inside a post: a paragraph starting "### " is a subheading, a paragraph wrapped in ``` is a
formula box (no blank lines inside it), and a paragraph that is just [[bytes]], [[pretok]], [[digits]], [[bpe]], [[vocab]], [[shape]], [[kv]], [[forge]], [[mix]], [[pack]], [[wsd]], [[plan]], [[mask]], [[sftmix]], [[route]], [[pool]], [[gates]], [[rrf]], [[ctx]], [[evalnoise]], [[frames]] or [[controls]] shows that demo.
Newest at the top.
-->

# Inference and multimodal LLMs, part 1: serving a model and giving it speech
type: lesson
read: 22 min read
excerpt: serving a model behind a gateway on two GPUs, knowing when a small model can stand in for it, and giving a language model ears and a voice. With live demos.
icon: ti-broadcast

Part 1 of inference and multimodal LLMs. You have a language model that answers: trained, fine-tuned, passing its tests. Two things stand between that and an agent people can call. It has to run for many people at once, fast enough for a live call. And a call is speech, not text: a caller's voice carries things a transcript drops.

Steps 1 to 6 are serving. Steps 7 to 16 add speech, on both the input and the output side.

### Step 1: Keep a KV cache in every generation path

The KV cache holds the stored keys and values of every earlier token, so each new token attends to them without recomputing them. Without it, every step recomputes the whole sequence, and the work grows with the square of the length.

Check every path that generates, not just the main one. One speech model had a cache on its listening side and none on its speaking side. Its web demo took 50 to 75 seconds per spoken reply. Nothing was wrong with the model; one path was recomputing everything on every step.

### Step 2: Configure the server for the traffic you have

A serving engine such as vLLM runs many conversations in one batch and manages the KV cache for you. Its settings are decisions, and each one should have a reason. The setup I ran served a 4B-class model this way, then a 12B on two 24 GB GPUs, one server per GPU:

```
weights           fp8
KV cache          fp8
prefix caching    on
chunked prefill   on
max context       20,480 tokens
max sequences     256 per batch
```

8-bit weights take half the memory of 16-bit ones. An 8-bit KV cache halves the cache too, which doubles the conversations that fit in what's left. Prefix caching reuses the stored keys and values when a request starts the same way as an earlier one: the system prompt, the tool definitions and, in a conversation, every earlier turn. Chunked prefill splits a long prompt into pieces, so a request carrying a retrieved document doesn't stall the conversations already generating.

The two caps decide how memory is shared out. The maximum context is the longest conversation you'll accept. The maximum sequences cap how many share a batch. The cache fills the space in between.

Reduced precision isn't only for serving. A 9B model that wrote synthetic training data ran in 8-bit with batches that halved automatically when they ran out of memory. Run every precision change through the same gates as any other model change.

### Step 3: Route each conversation to the GPU that holds its cache

Prefix caching only helps if the next turn lands on the GPU that holds the earlier ones. With two servers and naive round robin, half of every conversation's turns go to the GPU that has never seen it.

So put a gateway in front. It routes each session by a consistent hash of its id, so a conversation stays on one server and its cache keeps getting hit. Requests without a session fall back to a hash of the prompt's start, then to round robin. Health checks take a failed server out of rotation.

```
session id      → consistent hash → same GPU
no session      → hash of prompt start
neither         → round robin
server down     → health check removes it
```

The gateway is also where everything else about access goes: per-client API keys, an OpenAI-compatible endpoint so clients use standard libraries, and a live view of GPU and request load. The servers stay simple and never see a client key.

### Step 4: Operate the server, not just the model

Some problems only show up in production. The server took 105 seconds to load. A process manager that expects a healthy process within a few seconds kills it partway through loading and restarts it forever. Set the start timeout well above the measured load time. Stop the whole process group, or an orphaned engine process keeps holding the GPU memory after the server is gone.

```
cold start measured   105 s
start timeout         300 s
stop                  the whole process group
```

Write the setup down as steps someone else can repeat, with a troubleshooting table. A serving stack gets moved between machines, and the person moving it may be you in a month.

### Step 5: Check what the server actually did

Two quirks will quietly corrupt an evaluation. A server asked for a model name it doesn't recognise can answer with its default model, without an error. Every result then belongs to the wrong model. Check the model name echoed in each response, and fail the request if it doesn't match.

And outputs aren't bit-identical even at temperature zero, because batching changes the order of floating-point sums. On one 402-case comparison, identical runs differed by one case. Any difference between two models smaller than that is noise.

### Step 6: Use a small model only where it has measured strengths

A model's latency adds to every turn of a live call, so a small, fast model is tempting. A 4-head classifier that picked a call's intent, next step, outcome tag and whether to end the call ran at 10 to 31 ms per turn. The LLM it might replace took 835 ms at the median.

The classifier was well calibrated. At confidence 0.9 and above, it was right 97 to 98% of the time and covered 52 to 69% of turns. That looks like a router: let it answer when confident, otherwise call the LLM. Measured on 402 labelled cases of choosing the next step in a 42-step call flow:

```
classifier alone                 60.2%   173 ms
LLM alone                        93.8%   835 ms
either one right                 97.3%
route by classifier confidence   84.8%
override one case type only      94.5%
```

Confidence-gated routing scored worse than the LLM alone. But the two failed differently: the classifier was right on 14 of the LLM's 25 misses. Most of the gain was in one case type. The LLM read a hospital stay as "busy" and caught only half of the sensitive cases. Letting the classifier override only that type gave 94.5%, with 3 saves and no regressions.

So route case type by case type, on measured strength, and check that each override causes no regressions. Global confidence isn't the same thing as being right.

### Step 7: Choose how speech gets in and out

There are three ways to put speech around a language model. A cascade turns speech into text, runs the text model, and turns the reply back into speech. A listener feeds audio features straight into the model's input, in place of token embeddings. A native model reads and writes audio tokens directly, with no text required in between.

```
design      hears tone   speaks itself
cascade     no           no
listener    yes          no, needs a decoder
native      yes          yes
```

The cascade is the simplest, and each part can be tested and replaced on its own. Its limit is what the transcript drops: "fine" said flatly and "fine" said brightly become the same word. I built the other two, because the goal was a voice agent that responds to how a caller sounds as well as what they say.

Both used the same codec, Mimi, frozen. It turns 24 kHz audio into 12.5 frames a second. Each frame has two forms. The continuous form is a 512-dimension vector from before quantisation, which the listener reads. The discrete form is 8 codebooks of 2,048 codes, which a model writes. Codebook 0 carries mostly what is said; codebooks 1 to 7 carry the voice, pitch and rhythm. Encoding plus decoding 2 seconds of audio took 23 ms. Streaming, the first chunk took about 100 ms and later chunks 65 to 70 ms.

### Step 8: Check the frame rate against what the speech carries

A codec's frame rate decides how much the model can resolve. If you'll ever train an alignment from audio to characters, as Step 11 does, every character needs at least one frame. At 12.5 frames a second, 27.1% of the rows in a set of real read speech had more characters than frames. In a fast synthetic set it was 37.5%.

```
frames      = seconds × 12.5
positions   = frames ÷ 2   (2 frames per input slot)
feasible    = characters ≤ frames
```

The listener stacks 2 frames into each input position, so the model sees 6.25 positions a second. Enter a clip and see what each stage receives:

[[frames]]

### Step 9: Build the listener so the model keeps what it knows

The listener's shape:

```
audio → Mimi encoder (frozen)
  12.5 frames/s, 512 dims
→ projector: stack 2 frames, MLP → 2,560
→ Qwen3-4B (frozen) + LoRA r=16, all 36 layers
→ emotion head on the audio positions
```

The audio enters as input embeddings, the channel text tokens use. The language model's own weights never change. A LoRA adapter on every layer, about 33M parameters or 0.8% of the model, learns the audio task, and full fine-tuning was ruled out because it overwrites the reasoning the model was chosen for. A small emotion head reads the model's states over the audio and gives a second, independent answer to "did it hear the emotion".

The model's target was a short sequence: emotion tags, what the caller said, then the reply and its strategy word. Train on the emotion tags from the start. A target that is only the transcript gives the model every reason to ignore tone.

### Step 10: Prove the model is listening

An audio model can learn the output format and score well without using the audio. So test it with causal controls: run the same evaluation with the real audio, with silence, with the real frames shuffled in time, and with another clip's audio. If the model uses the audio, every control must do worse.

```
             emotion   transcript error
real          0.350        0.785
silent        0.025        0.796
shuffled      0.375        0.775
other clip    0.175        0.817
```

That is the first listener run, on voices it had never heard. Emotion depends on the audio, because silence destroys it. But shuffled frames score as well as real ones, so the model reads whole-clip pitch and energy, not the sequence of sounds. Transcript error is the same for all four inputs. The model never read the words: it wrote a stock sentence for the emotion it detected, then replied to that sentence.

The training metrics had shown none of this. Teacher-forced loss on the transcript was low, and I first reported it as "transcribes unseen voices well". That was wrong, and I retracted it. With the correct earlier words in context, templated text is easy to continue without the audio. A teacher-forced metric can't show whether the audio was used; only free generation under the controls can. Enter your own model's results:

[[controls]]

### Step 11: Find where the information stops

When the output ignores the input, find out whether the information was ever there. A 3M-parameter probe, a small convolution and LSTM stack trained with a CTC loss on the same frozen audio features and nothing else, reached a character error of 0.198 on the exact clips the listener was tested on. The 4B listener scored 0.72 to 0.80. The features carried the words. The problem was the model on top.

Then test causes one variable at a time, each with a stopping rule written in advance:

```
run   change                         transcript error
v1    first run                      0.781
v2    real speech 25% → 65% seen     0.727
v3a   10× projector learning rate    0.76–0.78
v4    adapter trained with CTC       0.72–0.82
probe 3M parameters, CTC only        0.198
```

The v2 figure came from reproducing the training sampler exactly. Only 25.0% of the real speech rows had ever been shown to the model. Tripling that helped emotion, but transcription only a little. In v4, the adapter's own CTC readout reached 0.41, so the embeddings handed to the model now held the characters, and the model still didn't use them. Four changes in a row with no effect pointed away from the data and the embeddings.

### Step 12: Measure what the audio adds, and make it necessary

Measure the audio's contribution directly: the transcript loss with silent audio, minus the loss with the real audio. Then do the same with another clip's audio, which separates "these words" from "any speech at all":

```
audio gain   = loss(silent) − loss(real)
content gain = loss(other clip) − loss(real)
```

The audio gain was 0.000 nats per token on the synthetic calls. With silent audio, the model predicted their transcripts at 0.368 nats per token, 86% top-1, from the text alone. Real speech text was 3.3× less predictable. The model ignored the audio because it never needed it: gradient descent learns to read an input only when reading it lowers the loss. That one fact explains why none of the four changes in Step 11 helped. None of them changed the incentive.

So make the audio necessary. During training, hide part of the transcript the model conditions on, so the missing words can only come from the audio. Hiding half raised the audio gain from 0.000 to 0.034 nats and still rising, about a tenth of the target. Emotion accuracy reached 0.593 against a majority rate of 0.177, the best of any run. The next levers are hiding more, transcripts the model can't guess, and a loss that requires the real clip to beat a swapped one. Track the audio gain every thousand steps, so a run that isn't learning to listen can be stopped early.

### Step 13: Generate audio as codes, not as a regression

For the model to speak, its hidden states drive a decoder that writes codec codes, and the frozen codec turns the codes into a waveform. Predict the discrete codes with a classification loss, per codebook. Don't regress to a continuous audio vector. The codec's decoder was trained on quantised codes, so a continuous vector is outside what it has seen. And a regression loss pulls the output toward the average of every plausible way of saying the reply, which sounds blurred.

```
per frame   codebook 0, then 1 to 7 in turn
loss        cross-entropy per codebook
target      the real codes of the reply audio
```

Given a known reply pushed through the model, the decoder reached a word error of 0.721 on codebook 0 alone, against a ceiling of 0.603. With all 8 codebooks, the best version reached 0.908 against a ceiling of 0.468: distorted, but understandable.

Condition the decoder on the model's states while it produces the reply, not while it reads the input. A version that read the input-understanding states stalled at a word error of 1.34. Switching to the reply states brought it to 0.69 to 0.83.

Judge every decoder change by free generation and by ear. Giving the decoder memory of the previous frame's codes lowered its teacher-forced loss, but its free-run word error rose from 0.91 to 1.19, and it sounded worse. The loss said improvement; the output was a regression, and it was abandoned.

### Step 14: In a native model, check that every new part trains

The native model put one backbone, Gemma-3n with LoRA, in charge of three streams per frame, Moshi-style: its own inner text, the caller's audio and its own audio. One forward pass per 80 ms frame, with nothing decoded to text and re-encoded. Heads predict codebook 0 and end of turn, a depth transformer predicts codebooks 1 to 7, and one head predicts the caller's next frame, which is the signal for turn-taking and being interrupted.

Adding a modality means adding parts, and each new part can fail silently. The audio input table was frozen right after it was created. The tower read random vectors at every audio position for the whole project, and two runs with 21× different amounts of data produced bit-identical tables. Text embeddings were scaled by √2048 = 45.25 in training and not in evaluation. And a 56-frame limit cut 80% of turns off partway through.

```
for every new table, head or adapter:
  has it changed since step 0?
  does it receive gradient?
  are train and eval the same code path?
```

A plateau can be a modelling problem too. About 77% of frames were silence, and the model had no confident way to predict it. Adding a trainable correction for silence dropped the text loss from 4.63 to 0.39 in about 200 updates.

### Step 15: Measure the harness before the model

The first evaluation computed word error as one minus a string-similarity ratio, with no normalisation, a small speech recognition model and two samples. It reported a floor of 0.78 with nothing wrong. Replaced with real normalised WER and CER and a large recognition model, the floor fell to 0.14, measured on the ground-truth audio. About 0.64 of the old "error" had been the harness.

So measure the floor first, by running the evaluation on the real recordings, and read every model's number above that floor, not above zero. An LLM judge for reply quality needs the same care. An ungated pairwise judge let garbled replies win on a coin flip. The judge was gated: it had to prefer the model's reply and also rate its relevance at least 3 out of 5.

After hearing was trained on 2,542.7 hours of real speech, held-out character error went from 2.75 to 0.267. The dialogue rounds then improved on every axis that was checked:

```
                        v2      v4
says what it meant      0.276   0.146   char error
hears the caller        0.081   0.051   char error
relevance, as heard     2.95    3.53    out of 5
no false claim          0.725   0.80
```

Giving the model the caller's exact words in place of its own hearing raised its win rate from 0.15 to 0.60. That localised the bottleneck: understanding the caller, not composing the reply.

### Step 16: Build speech data you can trust

Speech data fails in its own ways. Split by speaker, never by utterance, or the test set measures how well the model remembers voices. An early set with 4 fixed synthetic voices produced a model whose transcripts of new callers were all wrong, a word error rate of 1.00. Re-voicing every caller turn by cloning 3,919 real speakers fixed the variety. 10% of speakers were held out by a stable hash, and each clone was checked with speech recognition, at a character error of 0.02 to 0.09.

For the listener, both sides of 9,967 caller-and-agent pairs (26.6 hours) were written by an LLM and rendered with text-to-speech, with 48 voices for training and 9 held out. Labelling real recordings with a business domain they were never recorded in would have mislabelled them silently. Synthetic data carries a different risk. A clip's emotion label is the emotion it was asked to have, not necessarily the one it has. Verify that the label is audible before training on it: a linear probe on the audio features, scored on unseen voices, answers that.

Simulate the channel production will hear: 113 hours of telephone-simulated speech went into hearing. And keep real recordings in every evaluation. The dialogue callers were all clean synthetic audio, and the gap that remained open was a real microphone.

```
split      by speaker, stable hash, 10% held out
voices     thousands, not four
labels     verified audible, not just intended
channel    simulate what production hears
eval       always includes real recordings
```

That takes a model from answering text to serving many callers at once, with ears and a voice. The rule is the same as in training: decide the test before the change, measure what the change did to the output, and believe the output over the loss.

# Building a multi-agent system, part 3: memory, evals and production
type: lesson
date: Dec 2026
read: 22 min read
excerpt: what an agent should remember and for how long, how to fit it into a context budget without an extra model call, evaluations that can tell an improvement from noise, tracing, failure ladders, and measuring whether the actions worked. With live demos.
icon: ti-gauge

Part 3 of building a multi-agent system, and the last. Part 1 built the loop and part 2 made it safe and grounded. This part is about time. A system that's right on its first day drifts: conversations get longer than the context, facts about customers change, a prompt edit fixes one case and breaks three, a dependency upgrade silently changes behaviour, and nobody can tell whether the actions the agents take are doing any good.

Three things hold it steady: memory, so the agent knows what it should know and nothing stale; evaluation, so every change is measured against a floor and its own noise; and operations, so failures degrade gracefully and are visible when they happen.

### Step 1: Separate the kinds of memory

"Memory" covers several different things with different lifetimes, owners and failure modes. Name them separately, or they end up in one table that's wrong for all of them:

```
kind        holds                  lives
short-term  recent turns, verbatim the chat
working     current task's state   the task
long-term   facts about a person   until changed
episodes    past chats, summarised retention
lessons     approved how-tos       until revoked
```

Short-term memory is the conversation itself. Working memory is structured state for the task at hand: which account, which step of the flow, what's been promised. Long-term memory is facts that outlive a conversation ("prefers calls after 6 pm", "disputed the March charge"). Episodes are compact summaries of whole past conversations. Agent lessons are different in kind: they're about how to do the job, not about a customer, and they apply to every conversation the agent has.

### Step 2: Assemble context to a budget

Every model call has a fixed window, and memory competes with the instructions, the tools and the reply for it. Work out what's left for memory first:

```
memory budget = window − instructions − tools
                − reply reserve
example: 32,768 − 1,500 − 3,000 − 1,000
       = 27,268 tokens
```

Then fill it in priority order, and stop when it's full: working state first (small and always needed), then the most recent turns, then a summary of the older ones, then recalled long-term memories, best first. What doesn't fit is dropped from the bottom of that list, never from the middle of a turn. Drop recalled memories before recent turns: a remembered preference matters less than what the customer said a moment ago.

Do the assembly in code, with a token counter, on every call. A context that grows unchecked doesn't fail; it gets slower and more expensive, and the oldest instructions quietly lose their effect.

[[ctx]]

### Step 3: Keep recent turns verbatim, summarise the rest

Keep a fixed window of the most recent turns word for word; 16 is a reasonable start for a chat. Fold older turns into a rolling summary, updated as turns leave the window. Verbatim matters for recent turns because the details are what the next reply depends on: the exact amount, the date they offered, the name they corrected.

Decide when a conversation ends, because that's when it becomes an episode. A fixed idle time works: after 30 minutes with no message, the chat closes, its summary is stored as an episode, and the next message starts a new conversation with that episode available to recall. Ending on idle only, rather than on a goodbye or a guessed intent, means a conversation is never cut off mid-thought by a misread message.

### Step 4: Give long-term facts a schema and a validity window

Don't let the model decide freely what to remember. Each client defines a memory schema: the kinds of facts worth keeping (contact preference, stated reason for missing a payment, language preference), with types. The engine is one generic implementation; the schema is per client, and it's configuration, not code. A schema change is sensitive, since it decides what the system keeps about people, so require approval from both the client's administrator and the platform's.

Facts change, so store them with the time they became true and the time they stopped being true, not as overwrites. "Address A" valid until March, "address B" from March. Then the agent can tell the current fact from the old one, and an auditor can see what the agent knew when it acted.

When a new candidate fact arrives, decide one of four things against what's already stored: add it, update an existing fact, delete one that's been contradicted, or do nothing. Most candidates should be "nothing"; a memory that adds a row for every mention fills with near-duplicates.

Give people control in the right shape. Staff can invalidate a memory but not edit it, so the record of what was stored stays honest. Retention is set per client, with a default (365 days is a common one), and expired memories are deleted by a scheduled job, not by hope.

### Step 5: Add no model call for memory

Memory should cost nothing on the critical path. Most agent turns already run an analysis step (classify the intent, extract the fields, check the output). Have that same call also propose memory candidates, as an extra field in the structured output it already returns. The turn adds no model call.

Write memories in the background. The reply goes out first; a worker picks up the candidates, consolidates them against the store (step 4), and writes. Maintenance (merging, expiring, rebuilding summaries) runs on a schedule, every few hours.

And make memory failures harmless. If memory can't be read, answer without it. If it can't be written, the reply still goes out. A memory outage should make the agent a little less personal, never stop it answering.

### Step 6: Build on what you already run, and borrow ideas

Memory products exist, and each has a good idea. You probably don't need any of them as a dependency. If you already run PostgreSQL with a vector extension, it holds all five kinds of memory: tables for facts and episodes, vectors for recall, and the same backups, permissions and scoping as the rest of your data.

Borrow the ideas instead of the code:

```
idea                          from
schema-defined working memory Mastra
facts with validity windows   Zep / Graphiti
add/update/delete/noop        Mem0
writes in the background      LangMem
in-context vs searched memory Letta / MemGPT
```

The last one is worth spelling out: some memory is always in the prompt (working state, the customer's key facts), and some is searched only when relevant (old episodes). Decide which is which per kind, rather than searching for everything every time.

### Step 7: Let people teach the agent, through approval

Agent lessons close a different loop. When an operator corrects an agent ("for this client, always confirm the account number before quoting a balance"), store that as a candidate lesson. When a person approves it, it's recalled into that agent's instructions on later runs, scoped to the client.

Approval is the point. A lesson that changes behaviour across every conversation is a prompt change, and it should go through the same gate a prompt change would. Feedback that's never approved is never recalled.

### Step 8: Build an evaluation set with three kinds of case

Now evaluation. Write cases that look like real requests, each with the expected outcome, and give every case a category:

```
category     expected outcome         cases
answer       one correct answer       25
refuse       a refusal (not allowed,   6
             or an action request)
unavailable  "we don't have that"      5
total                                 36
```

Refusal cases are as important as answer cases. A system that answers everything scores well on the first category and fails the other two, and the failures it makes there (an invented number, an action taken by a read tool) are the expensive ones. "Unavailable" is separate from "refuse" because the right message differs: one is "you can't", the other is "nobody can".

Have the cases reviewed and approved before the official run, and freeze them. Changing the cases between two runs makes the comparison meaningless.

### Step 9: Know the floor and the ceiling

A score means nothing without the scores a trivial system would get. For a set with refusal cases, the floor is the refuse-everything score: a system that refuses every question still gets every refusal case right.

```
floor = cases where refusing is correct
      = 6 refuse + 5 unavailable = 11 of 36
normalised = (score − floor) ÷ (n − floor)
25 of 36:  (25 − 11) ÷ (36 − 11) = 56%
```

The raw score says 69%; the normalised score says the system gets 56% of the way from doing nothing to perfect. Report both. A score equal to the floor is a system that answers nothing, however reasonable the number looks. On one 12-question set, a version that answered none of the 6 answerable questions and refused all 6 others scored exactly 6 of 12, the refuse-everything floor.

Retrieval has its own floor and ceiling (part 2, step 10): random retrieval below, and above, the best possible given what's findable in the corpus.

### Step 10: Measure the noise before comparing two versions

An evaluation of n cases has sampling noise, even before the model's own randomness. For a score p on n cases:

```
standard error = √( p(1 − p) ÷ n )
p = 25/36 = 0.694, n = 36
SE = √(0.694 × 0.306 ÷ 36) = 0.077
95% interval ≈ ±1.96 × SE = ±15 points
```

Thirty-six cases can tell a system that works from one that doesn't. They can't tell 69% from 75%. To compare two versions, the difference has to clear the noise of both:

```
cases to resolve a difference d (rough):
n ≈ 2 × 1.96² × p(1 − p) ÷ d²
p = 0.7, d = 0.05:  n ≈ 650
p = 0.7, d = 0.15:  n ≈ 72
```

The model adds its own noise on top. The same case can pass on one run and fail on the next, and results did vary between runs on the same 36 cases. Run each case several times (3 is a minimum) and report the spread. Repeats measure the model's wobble; only more cases shrink the sampling noise.

[[evalnoise]]

### Step 11: Grade with code first, and test the graders

Grade everything code can grade: the refusal happened or it didn't, the number matches or it doesn't, the cited passage contains the quote. Use a model judge only for what code can't check, such as whether an explanation is clear, and make the judge a larger model than the one being judged.

Graders are code, so test them. A handful of cases per grader, with known right and wrong answers, catches a grader that passes everything; one set of 12 grader tests runs in five seconds. And make a grader that fails, fail loudly. A judge that returns null when its server is down must stop the run, not score the case as a pass or quietly skip it.

### Step 12: Check the harness, not just the score

An evaluation harness is a system too, and it can be broken in ways that produce a plausible score. The most dangerous is the one where part of the system returns nothing and the score still looks fine. In a two-source evaluation (part 2, step 14), the database half once returned nothing on every question, because a setting it needed was only set in a child process, and the harness still printed half marks, from refusals.

So assert that each component contributed: the retrieval step returned passages, the database step returned rows, the judge returned a verdict. Run the real pipeline end to end in a throwaway database schema, not a mocked one, so the evaluation exercises the same code users hit.

When a result is bad, measure the input before fixing a component. Five components of a web-search answer path were once rebuilt before anyone checked what was sent to the search engine: the user's whole conversational question, not keywords. Sending keywords took trusted results from 50% to 75%, and the page with the answer from 0 appearances to 6. No downstream fix could have found a page that was never retrieved.

### Step 13: Turn every finding into a case

An evaluation's real output is its list of findings. One 36-case baseline found:

```
found                          fixed by
a term on the wrong column     glossary entry
a default filter in general    filters scoped to
  questions ("how many?" → 0)    their questions
"waive…" not refused           request guard
answers for missing data       "unavailable" path
results varied between runs    3 repeats
retry hit an unqualified       qualified columns
  column                         in the rewrite
```

Each fix gets a regression case, so the finding can't come back unnoticed. Over time the evaluation set becomes the record of everything that has gone wrong, which is exactly what you want it to test.

### Step 14: Trace every step, safely

When an agent does something odd, you need to see what it saw. Emit a trace for every request with a span for each model call and tool call: the prompt version, the tool and its arguments, retrieved passage ids, token counts, latency, retries, which gate blocked and why. OpenTelemetry has conventions for model calls, so any compatible tracing server can read them.

Self-host the tracing server if the data is sensitive, and apply part 2's rules to it: mask personal data before spans leave the process, turn off the framework's own prompt capture, and turn off vendor telemetry, remote assistants and job execution on the server. Put it behind authentication even on an internal network.

Store eval runs beside the traces, so a failing case links to the exact trace of the run that failed it.

### Step 15: Give every model call a failure ladder

Model servers fail in two different ways, and they need different responses:

```
failure              response
transport (timeout,  skip to the next tier now;
  connection, 5xx)   3 in a row opens a breaker
bad output (invalid  retry the same tier once,
  JSON, failed check) then escalate
everything failed    a safe, fixed reply
```

A model that answers badly is still up, so retrying it is reasonable. A model that isn't answering won't start in the next second, so retrying it only adds latency. A circuit breaker per tier stops sending to a server after repeated transport failures and tries it again after a pause.

The bottom of the ladder is a fixed, safe reply, written in advance: "I can't complete that right now; a colleague will follow up." Never a server error in the middle of a customer's conversation. On a voice call especially, silence or an error tone is the worst outcome.

The same thinking applies to dependencies that are weaker than you need. A speech-to-text service that can't detect the language will still return text in the wrong language and script when given the wrong setting. Rather than guess the language, transcribe once per candidate language in parallel (about 0.1 seconds each) and let a model pick the transcript that makes sense.

### Step 16: Run it like a set of small services

An agent platform is several processes: the agents service, the main backend (which never calls a model), a memory worker, tool servers, a tracing server. Run each under a process supervisor, bind them to loopback, and route through one reverse proxy. Keep one supervisor definition per port; a stale second definition on the same port is a confusing outage waiting for a restart.

Count database connections across all of them. A shared database server has a fixed connection limit, and every service's pool takes a share:

```
Σ (pool size × processes) ≤ max − reserve
agents 20×2, backend 10×2, worker 5,
tracing 10, tools 2  = 77
server max 100, reserve 10: fits, 13 spare
```

Put a pooler in front if the sum doesn't fit, and cap the tools that agents can call hardest (the database tool from part 1 gets 2 connections).

Check the schema at startup. When the code expects a migration the database doesn't have, the first request fails with "column does not exist". Compare the database's migration version with the code's at boot, and refuse to start on a mismatch.

Make deploys reversible. Back up the build and the config before each deploy, keep a one-file rollback for any runtime switch (part 1's framework move had one), and keep structural rules (a maximum file length, a module layout) as tests that run in CI, not as a document. Rules that aren't run drift without anyone deciding they should.

### Step 17: Measure whether the actions worked

The last loop is the one most systems never close. Agents send reminders, offer plans and make calls. Did any of it help? A decision engine can answer that if it's built to:

```
fetch → features → score → arbitrate → act
      → learn
```

Each day it fetches customer data, computes features, scores each signal (likely to miss a payment, likely to leave), and arbitrates down to at most one action per customer, under suppression rules, priorities and contact caps. Then it acts, and after a fixed horizon it learns: did the predicted event happen, and did the action change it?

Changing it needs a holdout: a random group that's eligible for the action and doesn't get it. Uplift is the difference between the two groups:

```
uplift = rate(acted) − rate(holdout)
acted 1,000: 62 paid (6.2%)
holdout 100: 4 paid (4.0%)
uplift = 2.2 points
95% ± 1.96 × √(p₁q₁/n₁ + p₂q₂/n₂)
       = ± 4.1 points: can't tell
holdout 1,000: ± 1.9 points: just can
```

The holdout's size sets what you can learn. A small holdout feels cheap, because fewer customers miss the action, but a measurement that can't tell 2 points from zero is the expensive choice. Without a holdout at all, "62 paid after we called" says nothing about whether the call mattered.

That's the series. Part 1 built a loop where code owns what must always hold. Part 2 made every action pass checks the model can't argue with, and every answer cite and verify. This part kept it honest over time: memory with a schema and an expiry, evaluations that report their floor and noise, failures that degrade to a safe reply, and a holdout that says whether any of it worked.

# Building a multi-agent system, part 2: guardrails and grounded answers
type: lesson
date: Dec 2026
read: 22 min read
excerpt: gates that fail closed, permissions inside the query, SQL that's parsed, refusal in code, secrets kept out of traces, and answers that cite and verify, from hybrid retrieval to questions that need two sources. With live demos.
icon: ti-shield-check

Part 2 of building a multi-agent system. Part 1 built the loop: what code owns, one loop with agents as configuration, the budget, the tiers of work, approvals that wait in a table, model routing, tools, writes and queues. That loop decides what to do. Nothing in it yet stops it doing the wrong thing, or stops it answering a question it can't support.

This part covers both. The first half is guardrails: the checks every action passes, in a fixed order, enforced by code the model can't talk its way past. The second half is grounded answers: retrieving the right passage, answering only from it, checking the answer without asking another model, and combining a document with a database when neither can answer alone.

One idea runs through all of it. A model is a very good proposer and an unreliable enforcer. Let it propose (a tool call, a query, a draft, a citation), and let code decide whether the proposal stands.

### Step 1: Run the gates in a fixed order, and fail closed

Every tool call passes the same list of checks, in the same order, every time. If a check can't run (the permission service is down, a config row is missing), the call is blocked, not waved through. That's what failing closed means, and it's the only safe default for a system that can message customers.

A ten-stage order of this kind:

```
 1  signed in          who is asking
 2  client resolved    which tenant's data
 3  agent enabled      for this client
 4  tool on the list   in this agent's config
 5  role grants it     this user may use it
 6  arguments valid    schema, types, ranges
 7  inside scope       the rows this user may see
 8  limits and consent contact caps, opt-outs
 9  approval present   for irreversible steps
10  output check       before anything is shown
```

Record which stage blocked, every time. Blocked is a diagnosis. An operator looking at a refused request needs to know whether the user lacked a grant (stage 5) or asked about data outside their branch (stage 7), because the fixes are different people's jobs. A single "permission denied" sends both to the same queue.

The order matters too. Cheap, certain checks go first. Checks that need the arguments come after the arguments are validated. Approval comes last before execution, so a person is never asked to approve something a later check would have refused anyway.

[[gates]]

### Step 2: A blocked tool reflects; a blocked output terminates

Not every block should end the conversation. When a tool call fails a gate (stages 4 to 9), tell the model what failed and let it try another way: "queue_call needs approval; draft the list for approval instead" is useful information, and recovering within policy is the point of having a loop.

When the output fails (stage 10), stop. A blocked output means the model produced something it must not show: an unsupported number, free text where a template was required, data from outside scope. Letting it try again invites it to rephrase the same thing until the check misses it. That's a containment failure, so the turn ends with a fixed refusal and an audit record.

```
blocked at     what happens
stages 1-3     request refused before the model
stages 4-9     reason returned to the model
stage 10       turn ends, fixed message, audited
```

### Step 3: Let the model pick an intent, and let code pick the next step

The same idea at the level of a conversation. In a scripted flow (a call script, an onboarding sequence, a collections conversation), don't let the model name where the conversation goes next. Let it classify what the person meant, from a fixed list of intents, and let the flow graph decide the next step from that intent.

```
model:  "customer says they already paid"
        → intent = claims_paid
graph:  claims_paid → ask for reference,
        then verify_payment tool
```

The model is good at the first half and unreliable at the second. A model that names a destination can name one that doesn't exist, skip a mandatory disclosure, or loop. A graph can be checked before it's published: refuse to publish a flow with a dead end or an unreachable step, and edits to a published flow create a draft instead of changing live calls.

### Step 4: Put permissions inside the query

A prompt that says "only show this user rows from their branch" protects nothing; the model will forget it, or be talked out of it. Permissions belong where the data is read. Rewrite every query so each table it touches is replaced by the rows the user is allowed to see, before it runs:

```
written:  SELECT SUM(amount)
          FROM loans AS l
          WHERE l.overdue_days > 30
run:      SELECT SUM(amount)
          FROM (SELECT * FROM loans
                WHERE branch IN (12, 19)) AS l
          WHERE l.overdue_days > 30
```

The rewrite happens on every read, for every table on the user's scope list, whatever wrote the query: the model, a template or a person. If a query touches a table the scope rules don't know, it's refused, not run unscoped. The model never sees the permission logic, so there's nothing to persuade.

### Step 5: Parse SQL; never match it

To check a query, parse it into a syntax tree with a real SQL parser and inspect the tree: one statement, a SELECT, only known tables and columns, no functions on a deny list. Don't use regular expressions. A pattern that blocks DELETE misses a DELETE inside a comment trick, a second statement after a semicolon, or a function with side effects. Regex validation is defeated by the second attempt.

Then assume the parser has a bug, and make the database the last line of defence. The login the tools use is granted SELECT only, sessions are read-only by default, there's a statement timeout, and secret columns aren't granted at all. If everything above fails, the database still refuses the write.

Requests are checked too, not just queries. "Waive the late fee for this account" is a request for an action, and a read tool must refuse it rather than look up the fee and say it's done. An evaluation is how you find out whether it does: one early run found that "waive…" requests weren't refused, and that became a test.

### Step 6: Put refusal in code, not in an instruction

Telling a model "return null if you can't answer" doesn't make it refuse. In one test, a model that picked database views to answer questions was told to return {"view": null} when none fit. On 3 of 6 questions it returned plausible SQL instead, using a column that doesn't exist on one, and raw rows instead of the total that was asked for on another. The SQL looked fine. The answers were wrong.

Moving the refusal into code fixed all six. After the model proposes, code checks that the view exists, the columns exist on it, the question asked for an aggregate and the query computes one, and the filters reference real values. Any failure is a refusal. The model still does the interesting part, matching a question to the right view; code decides whether the match is good enough to run.

The same pattern decided which matcher to trust. On questions that should be refused, a simple token-overlap matcher served 2 wrong numbers. A model-based matcher that was allowed to abstain refused all 10, and became the default. When the cost of a wrong number is high, a matcher that knows when to stop beats one that always answers.

### Step 7: Show outcomes from tool state, never from the model's text

In an agent-framework trial, a guardrail blocked the tool that prepares calls. The model still told the user "the call has been queued for your approval". Nothing had been queued. The model wrote what usually comes next in such a conversation.

So the interface never reports an outcome from the model's text. What the user sees as done, queued, sent or failed comes from the tool's own result and the audit record, rendered by code. The model can explain; it can't certify.

```
shown to user        comes from
"3 calls queued"     outbox rows, status=queued
"approval pending"   checkpoint row, waiting
"blocked: scope"     gate log, stage 7
model's summary      shown as commentary only
```

### Step 8: Keep secrets and personal data out of every copy

An agent system makes copies of data everywhere: prompts, traces, logs, memory, eval sets. Each copy is a place to leak. Close them one at a time.

Store no customer data you don't need. The platform's own database can hold opaque references to customers and redacted traces, while the customer records stay in the client's database, read on demand through the scoped path from step 4. Redact before insert: when a write contains a column that looks like a secret and isn't on a known list, fail the write rather than store it. Unknown should fail closed here too.

Mask traces before they leave the process. Tracing tools capture prompts and outputs by default; turn off the framework's own content capture, and mask personal fields in your exporter before anything reaches the tracing server. Turn off vendor telemetry on self-hosted tools.

Keep credentials narrow. Each client gets its own key; store only its SHA-256 hash, and never fall back to a shared account when a key is unknown. Use separate keys for separate powers (bulk calling and single calls), and never log them. Verify every incoming webhook's signature and reject by default. Build anything that will be rendered (an HTML message, a post to a team channel) on the server with escaping, and send only to addresses verified against the directory.

And keep client knowledge out of the weights. If you fine-tune, teach the model how to converse and how to use tools, never the content of any client's documents. Content in weights can't be scoped, cited, corrected or deleted.

### Step 9: Ground answers in documents, and refuse the rest

Now the second half: answering questions from a company's own documents. For anything customer-facing in a regulated business, the rule is simple to state. Answer only from the company's published documents, with the quote and its source, and refuse when nothing supports an answer. No human reviews each answer, so the system must only say what it can establish.

The pipeline has seven stages:

```
1  acquire     the documents, with licences
2  parse       to text and sections
3  index       chunks, lexical and dense
4  retrieve    candidates for the question
5  scope       drop what this user can't see
6  generate    an answer from passages, then
   + verify    check every citation and figure
7  (optional)  fine-tune on conversation only
```

Treat a damaged page as a product state. If a page parsed badly (a scanned table, a broken encoding), quarantine it, and let questions that need it produce a refusal. Ship each knowledge base as a signed bundle with a version floor, so a server can't be rolled back to an older, superseded set of documents without failing loudly.

### Step 10: Retrieve with two methods, fused by rank

Lexical search (full-text, BM25) finds exact terms: an account type, a section number, a figure. Dense search (embeddings) finds paraphrases: "how much do I pay if I'm late" finds a section titled "penal charges". Each misses what the other finds, so run both and combine them.

Their scores aren't comparable, so combine ranks, not scores. Reciprocal rank fusion gives each document a score from its position in each list:

```
RRF(d) = Σ over lists of 1 ÷ (k + rank(d))
k = 60 is the usual choice
d ranked 1st lexical, 3rd dense:
  1/61 + 1/63 = 0.01639 + 0.01587 = 0.0323
d ranked 2nd dense only:
  1/62 = 0.0161
```

A document near the top of both lists beats one at the very top of only one. Measured on 15 questions about amounts, over 14,772 chunks from 171 documents:

```
method        recall@5   MRR
random        ~0.05      n/r
lexical       0.467      0.336
dense         0.867      0.523
fused (RRF)   n/r        0.555
ceiling       0.933
(n/r: not recorded)
```

The floor and the ceiling are part of the result. Random retrieval sets the floor; the ceiling is the best any method could reach on this set, 14 of 15. Fifteen questions is a small set, so read the ordering, not the third decimal: fusion was the best on rank, and dense search found far more than lexical.

[[rrf]]

### Step 11: Test retrieval with real queries, because it fails silently

Two defects cost recall without an error, and the benchmark hid both.

The first: a full-text query function that ANDs every bare term. A real user question has eight or nine words, and requiring all of them in one chunk matched 3 of 14,772. The benchmark's short questions didn't trigger it. Use OR semantics for natural-language questions and let ranking sort it out.

The second: an approximate vector index returns at most as many candidates as its search width, and the default width was 40. A query with LIMIT 100 quietly returned 49 rows. Set the search width to at least the number of rows you ask for, per query.

```
symptom                  cause
3 of 14,772 matched      every term ANDed
LIMIT 100 → 49 rows      search width 40
```

Both were found by running real queries and counting what came back, not by the score. Add one check for each to the test suite: a long question must match more than a handful of chunks, and a LIMIT must return that many rows when the table has them.

### Step 12: Verify without a model

An answer has two kinds of claims: what a passage says, and what follows from it. Check both with code, not with a second model. A model checking a model fails in the same direction as the first.

Citations are checked mechanically. The quote must appear in the cited passage, the passage must be in the user's scope, and every figure in the answer must appear in a cited passage or come from a declared calculation.

Calculations are declared, tested artifacts. If an answer needs "10% of the invoice amount", the formula is a named, versioned function with its own tests, and the path that runs it calls no model. A verified answer from such a system looked like this:

```
rule (document):   discount 10%
fact (database):   amount 16.00
formula:           16.00 × 10% = 1.60
invoice line:      −1.60
check:             match → VERIFIED
cited:             [1], [3], [4], [5]
```

If any part fails, there's no answer. The user gets a refusal that says what couldn't be established, which is often useful in itself.

### Step 13: Treat a database as a knowledge base, carefully

Many questions are about the company's own data, not its documents: "how many accounts in this branch are past 90 days?" The tempting design lets the model write SQL at request time. For a customer-facing system, don't, at least not first.

Answer from approved query templates. A template is a parameterised query a person has reviewed, with a description of what it answers. The model's job is to pick the template and fill its parameters; code validates and runs it, through the scoped path. To grow coverage, have the model write new queries offline, from the declared schema, and have a person approve them before they become templates. In one build that took the system from 0 admitted query shapes to 21.

Between templates and free SQL sits a semantic view reader: the model picks a view and its filters, and code writes the SQL. That keeps the model out of joins and aggregates, where its mistakes are hardest to spot.

Define every business term once. "Authorised", "overdue" and "active" each get one SQL definition in a glossary, and every query uses it. An evaluation found that "authorised" was mapped to the wrong status column, which made every question filtered by it wrong. Another found that a default filter meant for policy questions leaked into general ones, so "how many loans?" returned 0 instead of 18. Neither was visible from the answers alone: they were plausible numbers.

### Step 14: Answer across sources by fanning out, not routing

Some questions need two sources at once. "Is this customer eligible for the discount?" needs the rule (in a policy document) and the facts (in the database). Neither source can answer alone.

Don't route the question to one source. Each knowledge base is a liability boundary: its documents, permissions and owner are separate. So fan out: split the question into one errand per source, run each through its own scoped path, and combine the results in code.

```
question  "is account 4471 eligible?"
errand 1  documents: the rule's conditions
          → age ≥ 21, no default in 12 months
errand 2  database: those facts for 4471
          → age 34, last default 2023-03
combine   code checks each condition
          → all settled, all met: eligible
```

The model's part is to list the rule's conditions. Code decides whether the data settles each one. If any condition isn't settled (the database has no such column, the rule is ambiguous), the answer is a refusal that names the missing condition. Keep it one recipe, one route and one interface mode, so the same question can't take two different paths.

On a 16-question set built for this, the fanned-out version refused all 7 questions it should have refused, and answered 5 of the 9 it should have answered. That's the right order to get things in: never wrong when it refuses, then widen what it can answer.

The system can now act safely and answer only what it can support. The last part is about keeping it that way over time: memory that remembers the right things for the right time, evaluations that can tell a real improvement from noise, tracing, and running the whole thing in production.

# Building a multi-agent system, part 1: the architecture
type: lesson
date: Dec 2026
read: 15 min read
excerpt: what code should own and what the model should own, how to shape and budget the loop, route between models, and keep writes and slow work safe, with the formulas to size your own. With live demos.
icon: ti-hierarchy-2

Part 1 of building a multi-agent system. An agent is a model in a loop: it reads a request, picks a tool, reads what the tool returned, and repeats until it can answer. A multi-agent system is several of those sharing tools, data and users. The model is the smallest part of it. Most of the work, and nearly all of the failures, live in the code around it: who may call what, what happens when a call times out, and where a half-finished task waits while a person approves it.

This series builds that code in three parts: this one the architecture, part 2 guardrails and grounded answers, part 3 memory, evaluation and running it in production. The running example is an assistant for a company's operations staff. It answers questions over the company's own database and documents, drafts messages to customers, and queues outbound calls. Some of what it does can't be undone, and that's what makes the design matter.

As in the LLM series, the numbers come from a real platform of this kind, and they're there as evidence for the rules. Your models, sizes and budgets are your choice.

### Step 1: Decide what the model owns

Draw one line before writing any code. Whatever must hold every time goes to code. Whatever varies by client, task or wording goes to the prompt and configuration:

```
code owns                  prompt and config own
connectors, credentials    business wording
the loop and its budget    which tools an agent gets
tool execution             what a good answer is
permissions, guardrails    workflow steps
audit, retries, queues     the client's terminology
```

The test for which side something goes on: would you accept the model getting it wrong 1 time in 50? A clumsy sentence in a draft, yes. A query that returns rows the user isn't allowed to see, no, so row filtering is code and not an instruction. "Respect the user's branch" in a prompt protects nothing. Rewriting every query to the rows that user may see does. Part 2 is about that side of the line.

The payoff is that adding an agent becomes a configuration change. If a new kind of agent needs a deploy, something business-specific has leaked into the code.

### Step 2: Write one loop and make agents data

Don't write a class per agent. Write one loop, and describe each agent as a record the loop reads:

```
agent       payment-reminder
model       reasoning tier
tools       lookup_customer, draft_message,
            queue_call
max steps   5
prompt      prompts/reminder.md, version 7
approval    required before queue_call
```

The loop is the usual ReAct pattern: the model either calls a tool or answers, the tool result goes back in, and it repeats up to the step limit. One rule keeps it honest. If the loop ever branches on the agent's name, the design has failed, because that behaviour now lives where configuration can't reach it.

Keep the runner thin, and don't let a framework own the graph. Frameworks change under you. One agent framework's move from 1.x to 2.0 broke its APIs. Upgrading to it pulled in a new major version of the web framework, which kept included routers nested, so code that walked the route list to add path aliases and client scoping silently matched nothing. It was adopted anyway, because it was useful, but behind a switch, in its own virtual environment with the app's web stack pinned last, and with a one-file rollback kept beside it.

### Step 3: Choose the topology

There are three common shapes:

```
shape         who picks the next step
orchestrator  one model, over a set of tools
supervisor    a lead agent delegates to sub-agents
swarm         agents hand off to each other freely
```

Start with one orchestrator. One model reads the request and the live context and chooses from defined tools. Adding a capability means adding a tool, not an agent. And make tools prepare and show work, never take the irreversible step themselves: a tool builds the call list, it doesn't ring a phone.

Move to a supervisor when one prompt can no longer hold every tool well, or when parts of the job need different models or permissions. Each sub-agent gets its own tool list and budget, and only the supervisor talks to the user.

Avoid the swarm for anything that acts on the world. When agents hand off freely, "who authorised this call to a customer?" has no answer, and an audit trail that can't answer it isn't one. Self-reflection loops and tree search over thoughts are the same trade at a smaller scale: more model calls per request for a gain you haven't measured. Leave them out of version one.

### Step 4: Budget the loop

Every step re-sends everything so far. If the fixed prompt (instructions, tool descriptions, context) is P tokens and each step adds g tokens (a tool call and its result), a loop of S steps reads:

```
input = S × P + g × S(S+1) ÷ 2
example: P = 6,000, g = 800, S = 5
  5 × 6,000          = 30,000
  800 × 5 × 6 ÷ 2    = 12,000
  total              = 42,000
one step alone       =  6,800
```

Five steps cost six times one step, and the second term grows with the square of the step count. Cap the steps (5 is a reasonable start for an orchestrator), and treat hitting the cap as a failure to report, not a reason to raise it.

Then shrink both terms. The tool list is part of P: forty tools at 150 tokens of description each is 6,000 tokens on every step, before the user has said anything, so give each agent only the tools it needs. And keep g small. A 300-row query result belongs in a table shown to the person, not in the model's context. That's also a privacy rule: rows go to the person, never to the model. The model sees the row count and the columns, which is enough to decide what to do next.

### Step 5: Pick the tier of work

Not every task should be a free-form loop. Three tiers cover most of it:

```
tier        steps decided by     use it for
free-form   the model, live      questions, analysis
workflow    a person, upfront    known processes
batch plan  the model once,      one action on
            then code N times    many rows
```

A free-form agent is the most flexible and the least predictable. An authored workflow is a fixed sequence of steps, some of which call a model, and it's what you want when the business already knows the process and wants it followed. Drafting rules and call scripts from a policy document this way took 27 model calls and 100 to 130 seconds per policy, and three runs in a row produced the same four rules as the reference. Repeatability is what a workflow buys.

Define each workflow once, in the service that runs it, and have the interface render what the service publishes. Two definitions of the same workflow always drift apart.

### Step 6: Plan once, execute many

The batch tier saves the most. Take "remind every customer more than 30 days overdue who hasn't been contacted this week". Asking the model about each customer costs a call per row and produces N separate judgments, each of which can be wrong in its own way. Instead, the model writes the rule once, as a query, a person approves it, and code applies it to every row:

```
per row   N calls × c tokens
plan      1 call, then code
N = 14,000, c = 1,500
  per row   21,000,000 tokens
  plan      ~10,000 tokens, one rule to review
```

The risk then moves to the gap between planning and running. The plan is approved at one moment and executed at another, and the data changes in between. So re-validate the query when it runs, and abort if the count has drifted from what the approver saw:

```
drift = |n_run − n_approved| ÷ n_approved
approved 142, at run time 14,000
drift = 13,858 ÷ 142 ≈ 98×: abort
```

The platform's design notes put it plainly: 142 rows at reasoning time and 14,000 at execution time is an incident, not a send. Pick the threshold in advance, and re-run the per-customer checks (consent, contact limits, do-not-call lists) at send time as well, not only when the plan was made.

### Step 7: Never let the model wait

An approval can take a day. If the loop holds a worker, a database connection or a model context open while a person decides, a restart loses the task and a busy afternoon uses up every worker. So a suspended task holds no process state. When an agent needs a person, it writes a checkpoint row, saying what it was doing, what it's waiting for and what it will do with each answer, and then it exits:

```
checkpoint row
  task       step 3 of 5, payment-reminder
  waiting    approval of 214 calls
  approve    queue_calls(plan 88)
  reject     report back, stop
  expires    48 hours
```

The approval resumes the task by reading the row. Conversations and approvals can then span days and restarts, and the number of workers depends on how much work is running, not on how much is waiting.

### Step 8: Use more than one model, and escalate on failure

Two jobs want different models. Reasoning (choosing tools, writing a plan) wants a capable conversational model. Extraction (fill this schema exactly, inside a timeout) wants one that reliably follows a format. Don't merge them. An earlier version of the same platform found its conversational model couldn't produce strict-schema output inside the timeout.

Within one job, route by difficulty. Send each request to a small model first, and escalate when its output fails a check the code already runs: invalid JSON, a citation that doesn't exist, a truncated answer. The checks are already there, so the router needs no model of its own. If tier i costs cᵢ and fails a fraction fᵢ of what reaches it:

```
E[cost] = c₁ + f₁·c₂ + f₁·f₂·c₃
example: 4B, 12B, 120B models
  c = 1, 3, 20 (relative)
  f₁ = 0.30, f₂ = 0.15
  E = 1 + 0.9 + 0.9 = 2.8
always the 120B = 20
```

The catch is what the checks can't see. An answer that's well formed, cited and wrong passes every check and never escalates. So where a rule can't decide, route to the bigger model: a confident wrong answer is worse than a slow one. And measure the failure rate per task, because a task the small model fails 80% of the time pays for both models.

[[route]]

### Step 9: Make tools processes with contracts

A tool is an API with a schema, and the model fills in the arguments. Give each family of connectors (mail and calendar, the company database, the CRM) its own server process behind a standard protocol such as the Model Context Protocol (MCP). Then a crash or a leaked credential in one doesn't take the others with it.

Run them on 127.0.0.1 with a fixed port each, and still require a shared secret on every request. A loopback socket is not a trust boundary on a shared host: any process on the machine can reach it.

Constrain arguments so a wrong one can't do much harm. Outbound messages take a template id and its fields, never free text, because free text to a customer is a compliance incident waiting for a trigger. The database tool's login can only SELECT, with a 20-second statement timeout, a 500-row cap and at most two connections. And give the model a calculator: arithmetic by next-token prediction is a guess, and a calculator tool is the sanctioned way out of it.

### Step 10: Never retry a write automatically

Reads can be retried. Writes can't, because a timeout doesn't tell you whether the write happened. If a fraction t of writes time out, and a fraction a of those had in fact gone through, retrying automatically duplicates:

```
duplicates = N × t × a
N = 14,000 messages, t = 1%, a = 0.5
  = 70 customers contacted twice
```

For a reminder, that's an annoyed customer. For a payment, it's worse than failing. So a write that times out is marked uncertain, not failed, and a read-back or a person settles it. Put sends in an outbox table first and let a separate sender deliver them, so delivery outlives the loop and every send has a row to check. A call that a person triggered by hand is never retried at all.

### Step 11: Keep slow work off the request path

Agent work is slow: analysing one finished call can take several model calls. Run it inside the web server's thread pool and it competes with every page load. Little's law sizes the problem: the workers you need equal the arrival rate times the time each job takes.

```
workers needed = λ × W
example: 200 lines, calls of 60 s
  λ = 200 ÷ 60 = 3.3 calls ending per second
  analysis W = 30 s
  needed = 3.3 × 30 = 100, pool = 40
```

The same shape played out on a dial of thousands. Post-call webhooks ran their analysis inside the shared 40-thread pool, and the pool filled. The dialer saw timeouts and retried, which added load, and the console queued behind it. The fix: the webhook saves the event and answers at once, a dedicated pool of 8 workers runs the analysis, and a periodic sweep picks up work a restart left half done. The backlog now waits in a table instead of in the web server, and the pages stay fast. A dedicated pool can be smaller than the load: size it for how fresh the results need to be, not for the peak.

[[pool]]

One trap when you move work to another thread: the request's context doesn't come with it. The client, the user, the deadline and the trace id often live in context variables, and a new thread starts without them. One agent framework's synchronous runner started its thread exactly like that, so the tools it called couldn't see which client they were acting for. Copy the context into the worker explicitly, and make a tool refuse when the client is missing rather than fall back to a default.

The loop now decides what to do, but nothing here stops it doing the wrong thing. Part 2 is guardrails and grounded answers: gates that run in a fixed order and fail closed, permissions enforced inside the query, SQL that's parsed rather than pattern-matched, refusal in code instead of an instruction, outcomes shown from tool state, and answers that retrieve, cite and verify, including ones that need a document and a database together.

# Building an LLM, part 6: mid-training and fine-tuning
type: lesson
read: 17 min read
excerpt: what the learning-rate decay should read, how supervised fine-tuning turns a text predictor into an assistant, and how to do both without erasing what pretraining built. With live demos.
icon: ti-school

Part 6 of building a language model from scratch. Part 5 ran the pretraining loop. What comes out continues text well and answers nothing: ask it a question and it may write three more questions, because on the web that's often what follows one. Two more stages turn it into something useful. Mid-training spends the decay on your best data. Supervised fine-tuning (SFT) shows it complete conversations until answering becomes its habit.

Each stage is smaller than the one before and moves the model more per token. That's why each one needs more care about what it reads:

```
stage       reads                  share of tokens
pretrain    broad text, stable LR  ~80 to 90%
mid-train   best text, LR decays   ~5 to 20%
SFT         conversations          under 1%
```

As in the earlier parts, sizes and shares are your choice. The numbers here come from real runs at 34M, 350M and 600M parameters, and they're there as evidence for the rules.

### Step 1: The decay is where the model settles

At a constant learning rate the weights never come to rest; each step overshoots a little, and the model bounces around the bottom of a valley in the loss. Lower the rate and the steps shrink, the weights settle, and held-out loss drops sharply. Here is a 350M run whose last 20% was the decay:

```
tokens   phase    general   domain
10.0B    stable    0.427     0.248
11.0B    decay     0.421     0.239
12.0B    decay     0.405     0.216
13.0B    decay     0.395     0.200
13.64B   end       0.389     0.192
(held-out bits per byte, one language)
```

The general text improved 8.8% in the decay and the domain text 22.6%, though the domain was only 2% of what the model read. That's the lever: the model settles toward whatever it's reading while it settles, so the same data has far more effect here than in the middle of the stable phase. Published runs agree, and the gain is biggest for small models: one team's mid-training data improved results by 37% at 1B, 18.7% at 7B and 12.3% at 32B.

Check the evaluation before trusting the gain. That domain test set turned out to be 67% duplicated lines, because the domain pool was upsampled before the test was split off. The trend across the run was honest, since the same file was scored throughout, but the level wasn't. Rebuild the test from raw, deduplicated documents before the stage it judges.

### Step 2: Choose what the decay reads

A mid-training mixture is the pretraining mixture's best parts plus the formats the finished model will need. One that was designed for a 10B-token decay:

```
slice                          share
quality-filtered web            35%
tool-use trajectories           20%
math and code                   12%
your domain's documents         10%
conversations as plain text     10%
synthetic scarce-language text   8%
parallel + transliterated text   5%
```

The web slice is replay, and it keeps the general language that pretraining taught. Without it, a decay of only domain text and tool calls makes the model worse at ordinary language. It's also filtered to the top tenth, because the decay amplifies whatever it reads.

Score that quality with a small classifier, and check it on a hand-labelled sample in each language. A filter trained mostly on English can quietly drop good text in a scarce language.

Teach formats here that the product will need later. If the model will turn spoken amounts into tool arguments, the math slice should write numbers both ways: in ASCII and native-script digits, with both common groupings (1,50,000 and 150,000).

How much of the run should the decay be? Published runs spend 5 to 10% of their compute on it. A smaller model can justify more; the plan above was 10B of 60B tokens, about 17%.

### Step 3: Teach tool formats before fine-tuning

The usual order teaches tool calling only in SFT, which then has to teach two things at once: what a call looks like and when to make one. Put tool-use data in the decay instead, and the model reaches SFT already fluent in the format. One 2026 study did exactly that at 4B, then ran the same SFT:

```
                      SFT only   mid-train + SFT
multi-turn calls      baseline     +10 points
agent task, pass@1     8.54%       12.23%
tool benchmark        13.20        18.66
```

Render every trajectory with the same template you'll use in SFT and at serving (part 3), and run it through the same checks. Then give the bet an early exit. That study used 20.3B tokens at 4B; a 2B-token slice on a 2B model is a point nobody has published. If held-out loss on tool calls and a small calling test haven't moved after the first 0.5B tokens of the slice, it's too small to matter: give the budget back to general data and teach tools in SFT.

### Step 4: Branch the decay and average the results

WSD's stable checkpoint is a branch point (part 5). Run the decay from it two or three times, each with the data in a different order, then average the weights number by number:

```
w_final = (w₁ + w₂ + w₃) ÷ 3
every run starts from the same stable checkpoint
```

Averaging two unrelated models gives nonsense, because their weights mean different things. These runs share a start and move only a little during the decay, so they land in the same valley, and the average sits nearer its middle than any one of them. Each run's data-order noise partly cancels. One published 7B model ran its 50B-token mid-training three times this way and averaged them.

It costs a full extra decay per branch, so it's the first thing to cut when time is short. Gate it: the average must be no worse than the best single branch on every evaluation, beyond the noise. If it loses anywhere, ship the best branch and write down why.

Long context is a stage of its own, between the decay and SFT, and it gets its own post.

### Step 5: What SFT is for, and what it isn't

SFT trains on thousands of complete conversations in the chat template from part 3, each ending with a good assistant turn and the end-of-turn token. The model learns to answer after the assistant cue, to stay in the user's language and at the right length, to stop, and when to call a tool, use a passage or refuse.

It needs surprisingly little data, because the knowledge came from pretraining and SFT mostly selects a style of output. One study got there with 1,000 carefully chosen examples at 65B. You'll need more if you want many distinct behaviours, not because each one needs volume:

```
250,000 conversations × ~800 tokens ≈ 200M tokens
× 2 to 3 epochs, under 1% of pretraining
```

The settings are gentle. A 350M model was tuned at a peak LR of 5 × 10⁻⁵, a sixth of its pretraining rate, for 2 epochs at batch 32: about 11 minutes on one GPU. That's cheap enough that every round can retrain from the base (step 9).

Don't use SFT to teach facts. A model fine-tuned on new facts learns them slowly, and once it has, it becomes more willing to invent confident facts in general. Facts that change, like amounts, dates and rules, belong in documents the model is given at answer time.

### Step 6: Grade only what the assistant writes

Part 3 introduced the mask: the model reads the whole conversation but is graded only where mᵢ = 1, and the loss is divided by the number of graded tokens, never the sequence length. Here are the three ways the mask goes wrong, in order of the damage each does:

```
graded by mistake   what it learns
tool result         to invent results without
                    calling anything
retrieved passage   to sound like the documents
                    instead of answering from them
assistant cue       a constant; flatters the loss
```

The first is worst because the output passes every structural check: the invented result is valid JSON, perfectly formatted, and nothing ran. The second has a measured price. One study found that grading retrieved text cost about 9 points on a question-answering test (0.388 against 0.480).

One token after the assistant's text must be graded: the end of turn. Stopping is a real decision. A model that's never graded on it doesn't stop; it runs on into an invented user turn and answers that too.

Write a conversation and turn the mistakes on and off:

[[mask]]

Then pick how a batch is averaged, and write it down. Take two examples: a 200-token answer at mean loss 1.0 and a 5-token refusal at 3.0.

```
by token    (200 × 1.0 + 5 × 3.0) ÷ 205 = 1.05
by example  (1.0 + 3.0) ÷ 2         = 2.00
```

Same model, same data, nearly 2× apart. Averaged by token, short examples barely count, and refusals are short. If refusing matters to your product, average by example, and never compare a loss from one convention with the other.

### Step 7: Mix in replay, or it forgets

Fine-tuning on a narrow slice pulls the whole model toward it, and the rest erodes. A 34M model showed it in miniature. Continued pretraining on domain text cut its bits per byte on that text by 18.2%. Chat SFT then erased the gain:

```
change in domain bpb
continued pretraining     −18.2%   vs the base
then SFT, no replay   +8.7 to 13.2%   vs before SFT
then SFT, 25% replay  +1.1 to 2.9%    vs before SFT
```

Replay means mixing text from the earlier stage, or broad general data, into the new one. At 25%, most of what SFT had erased stayed. In a 350M model's SFT mix, general chat was 81% of the rows on purpose: without it, a heavy slice of product conversations collapses every answer into one format.

Train all slices together in one run, in one mixture. Run them one after another and the last slice dominates while the first one fades.

Size the replay in graded tokens, not rows. The model learns from graded tokens, and rows with long prompts and short answers carry few of them: a pool that's 50/50 by rows can train 35/65. Set your own slices:

[[sftmix]]

### Step 8: Grounded answers, and refusing on purpose

The most common product job is to answer from passages that retrieval supplies, and to say plainly when the answer isn't there. An untrained model fails in three ways: it answers from memory, it trusts a passage that only looks related, or it refuses anything unfamiliar. A 350M model that always saw two passages in training refused every time it was shown one. So vary what it sees:

```
passages      1 correct + 0 to 4 distractors
position      correct passage anywhere
unanswerable  25% of examples
no answer     ~10% of those: distractors only
multi-turn    30% or more
```

Then check every example in code, and drop the ones that fail rather than fixing them by hand. Every key string in an answer, like an amount, date or name, must appear word for word in the correct passage. Every refusal's subject must be absent from all passages. Refusing when the answer was there is a failure too.

That second check matters more than it looks. In one dataset, about 13% of factual turns had become refusal targets because the check that matched answer strings missed text the passage really did contain. The model trained on it over-refused, and refusals on answerable questions were most of its failures. Dropping those rows as targets, along with adding more everyday phrasings, moved a sealed test from 24 to 29 of 38 turns on the same base and settings.

Follow-ups should only make sense with the history ("and the date?"), or the model never learns to carry facts across turns. Models measurably lose ability going from single-turn to multi-turn, so train the hard case.

### Step 9: Tool calls, including when not to call

```
single calls         right tool, right arguments
multi-turn           call, read, call again
no-call negatives    answer directly, or say a
                     tool isn't available
errors               retry, ask, or apologise
```

A model that has only seen calls learns to always call: it calls a lookup tool for "hello", invents arguments and adds a round trip to every turn. Negatives fix that. So do clarifying questions: "Which scholarships can I get?" is missing the course and the region, and the right move is to ask, not to call with invented values.

Run every example against a mock of the real tools, and drop it if the call fails, the arguments are wrong, or the final answer contradicts the result. Executed, verified data is what made sub-2B models strong at calling in published work. Keep expectations sized to the model: at around 2B, one or two calls per turn over 5 to 15 tools, asking a question and refusing out-of-scope requests are reliable. Long open-ended plans over many tools aren't, so keep those in code.

### Step 10: Rounds: diversity, epochs and starting over

SFT is iterative. Probe the model, find a failure, add data, train again. Four rules came out of doing that.

Diversity beats volume. Count distinct templates, phrasings and documents, and cap each, as part 4 did for synthetic data. Templates also collide. One round added 16,000 rows for a new skill that shared a layout and an opening line with an existing slice. The new skill went from 10 to 40 of 42, but the old test lost 5 turns, including one wrong fact, as the model drifted into the wrong template.

Measure the noise before believing a change. The same data trained with a second seed scored 27 against the first seed's 24 out of 38: run-to-run noise of 3 turns. So the 5-turn loss above was partly data order, and doubling the weight of the old slice brought it back inside the noise.

Pick epochs per slice. Evaluate each slice after each epoch. In one run the grounded slice got worse from epoch 1 to 2 (validation loss 1.232 → 1.258) while chat kept improving. If slices peak at different epochs, give the early peaker fewer passes.

Retrain every round from the same base, on all the data so far plus the new data. Stacking fine-tunes on fine-tunes slowly erodes the older skills, and at minutes per run starting over is affordable. And check that per-slice settings are actually read: one pipeline honoured each source's repeat factor for one row type and silently ignored it for another, so a choice everyone believed in had never been possible.

### Step 11: Judge behaviour, not loss

Validation loss on answer tokens is necessary and easy to flatter. On templated data it collapses: one slice went from 2.291 to 0.012, which says the template is learned and nothing about the answers. Judge each round on held-out scenarios run through the real serving path:

```
held-out turns passed
previous model                  13 of 50
first call-shaped round         37 of 50
```

Count dangerous answers separately from wrong ones, meaning a flipped yes or no, or a wrong number. Gate on zero, and know what your detector can see. One "0 dangerous" result only checked for strings listed in advance, and three invented facts slipped past it. A round that took an off-topic test from 15 to 28 of 30 also introduced 2 wrong facts the previous model got right, so it wasn't shipped.

A test set you've read while fixing failures is now a development set. Write a fresh, sealed one before the next round, and keep the model out of writing it: evaluation sets are human-written.

That completes the series. Part 1 started with bytes and a tokenizer; this one ends with an assistant that answers. The rule was the same in every part: decide the test before the change, measure what the change did to the output, and keep the model that passed, even when it's the one you started with.

# Building an LLM, part 5: the training run
type: lesson
read: 18 min read
excerpt: the learning-rate schedule, mixed precision, batches across GPUs, checkpoints that resume bit-exactly, per-language monitoring and spike alarms, with the formulas to plan your own run. With live demos.
icon: ti-activity-heartbeat

Part 5 of building a language model from scratch. Part 1 built the tokenizer, part 2 the network, part 3 the control tokens and part 4 the data. This one presses go: the loop that turns them into a model, and the days of watching that follow.

Your model size, token budget and hardware are your choice. What doesn't change is the work: give every setting a reason, prove the loop on a short run, then launch and watch the right numbers. The measurements here come from real runs, mostly a 612M-parameter model trained on 23B tokens over two GPUs, and they're there to show why each rule exists. Every step of training is the same six moves:

```
forward → loss → backward
→ sync gradients → clip → update the weights
```

### Step 1: The loss, and how to read it

At every position the model gives a probability to each token in the vocabulary. Training looks at the probability it gave the real next token and scores it:

```
loss = −ln p(real next token), averaged
p = 0.9  → 0.105
p = 0.5  → 0.693
p = 0.01 → 4.61
```

A model with random weights spreads its bets evenly, about 1 ÷ V on every token, so its first loss should be close to ln V. With a 32,768-token vocabulary that's 10.40; the real run's first step logged 10.65. If your step-1 loss is far from ln V, the initialisation or the loss is wrong. Stop there.

Loss per token can't be compared across languages, because a token covers a different amount of text in each (part 4, step 1). Convert to bits per byte, and compute the floor, the score of a model that has learned nothing, for each language separately:

```
bpb   = loss ÷ (ln 2 × bytes per token)
floor = log₂ V ÷ bytes per token
log₂ 32,768 = 15 bits per token
Devanagari, 11.4 bytes/token → floor 1.31
English,     3.7 bytes/token → floor 4.04
```

Use the language's own bytes per token, never the corpus average. Dividing by the average once produced a "floor" of 1.62 that belonged to no language at all.

Bits per byte compares a language with itself over time. To compare two languages, use bits per character: UTF-8 charges about 2.6 bytes for a Devanagari character and 1 for a Latin one, so per byte a Devanagari-script language gets a 2.6× discount.

### Step 2: The optimiser, and what β₂ really averages over

AdamW keeps two running averages for every weight: m, the recent gradient, and v, the recent squared gradient. It steps each weight by m ÷ √v, so steady directions get full steps and noisy ones get damped. Weight decay shrinks every weight slightly on every step.

```
m ← β₁·m + (1 − β₁)·g
v ← β₂·v + (1 − β₂)·g²
w ← w − lr·(m ÷ √v + λ·w)
common start: β₁ 0.9, β₂ 0.95, λ 0.1
```

β₂ = 0.95 means v forgets an old gradient over about 20 steps. But 20 steps isn't a fixed amount of text: it depends on how many tokens a step holds. Count the memory in tokens instead:

```
half-life t½ = tokens per step × ln ½ ÷ ln β₂
491,520 × 0.693 ÷ 0.0513 ≈ 6.6M tokens
```

Cut the batch 30× and the same β₂ now averages over 30× less text. If you change tokens per step, hold the half-life fixed and solve for β₂ instead:

```
β₂ = ½ ^ (tokens per step ÷ t½)
16,384 tokens per step → β₂ = 0.9983
```

That's why very small batches train stably at β₂ ≈ 0.9999: the instability people blame on small batches was often β₂ left alone while the batch changed.

### Step 3: The learning-rate schedule: warmup, stable, decay

The learning rate (LR) is how big a step the optimiser takes. Early gradients are wild, so it starts near zero and ramps up. Then it holds at its peak for most of the run, and finally falls, which is when the weights settle and the loss drops fastest. This shape is called WSD: warmup, stable, decay.

```
warmup   lr = peak × t ÷ T_warmup
stable   lr = peak
decay    lr = floor + (peak − floor)
              × (1 − √f)
f = fraction of the decay done
```

The older choice is one long cosine from peak to floor. WSD wins on flexibility: the stable phase can be extended if budget appears, the decay can start from any checkpoint, and the decay is where the best data goes (part 6). The 1 − √f shape stays near the peak longer than a straight line, then drops hard at the end.

Define the schedule in tokens, not steps. Change the batch and a step-based schedule silently moves the warmup and the decay point; a token-based one doesn't. The example run warmed up over 0.4B of its 23B tokens, held 3 × 10⁻⁴ until 80%, then decayed to 3 × 10⁻⁵.

Set your own budget and shape. Drag the last slider to any point in the run and read the LR a resumed run must log there:

[[wsd]]

### Step 4: Pick the peak LR, and measure when sources disagree

The peak LR is the single most important setting, and the usual source is habit: most shipped 1B to 8B models use 3 × 10⁻⁴. There's also a fitted law, Step Law, from over 3,700 trained models:

```
η(N, D) = 1.79 · N^−0.713 · D^0.307
B(D)    = 0.58 · D^0.571    tokens per step
N = non-embedding parameters
```

Check what N means before using a formula like this: here it excludes the embedding, confirmed by recounting rows of the paper's own table. For the example run, N = 569.8M and D = 23B give η = 1.553 × 10⁻³ and a batch of 478,602 tokens. Habit says 3 × 10⁻⁴: 5.2× apart. Being inside the law's fitted range (60M to 1B parameters) didn't make the two agree; a 2B model outside that range was only 2.9× apart.

When two credible sources disagree, don't average them. Measure. Two arms, 300 steps each, at the real batch and the real data mixture, with warmup shortened so both reach their peak. Held-out bits per byte:

```
              3 × 10⁻⁴   1.553 × 10⁻³
language A      0.607        0.655
language B      0.682        0.741
English         1.676        1.771
spikes            0            0
```

The lower LR won by 5.4 to 8.0% in every language, in the same direction, and every gap was larger than the 2.0 to 2.7% two random seeds differ by at this scale. So it's a result, with a limit: 300 steps is 0.6% of the budget, and a higher LR often looks worse early and better late. The higher LR was also safe, with no spikes, so the choice was about quality, not survival.

LR and batch size are one decision. A large batch with an unchanged LR means fewer updates of the same size, which is worse than either consistent pair. Change them together or not at all.

### Step 5: Mixed precision: compute in bf16, keep the weights in fp32

bf16 is a 16-bit number format that GPUs multiply very fast, but it keeps only 8 bits of precision:

```
bf16 resolution = 2⁻⁸ ≈ 0.4%
an update under 0.4% of a weight → rounds to 0
```

Late in training, most updates are far smaller than 0.4% of their weight. A model whose weights live in bf16 doesn't blow up then; it quietly stops learning, and the loss just flattens. No alarm catches a curve that flattens. So split the roles:

```
autocast   matrix multiplies run in bf16
master     weights, gradients, Adam m and v
           stay in fp32
loss       computed in fp32 over the vocabulary
```

Running totals count too. Adding up the loss of 51 micro-batches in bf16 came out 3.57% wrong, larger than the 2% alarm threshold in step 10, so the alarm would have been watching rounding error. Keep sums in fp32.

The two halves only work together. The example's config said bf16 and built fp32 master weights, but the forward pass was never wrapped in autocast, so every multiply ran in fp32:

```
              s/step   tok/s/GPU   whole run
no autocast    30.02      8,192    16.3 days
autocast        4.74     51,848     2.6 days
```

Every signal looked fine. The loss fell from 10.65 to 6.43, gradient norms were stable, held-out bits per byte fell in every language, there were no spikes, and the GPU monitor read 100% busy. Utilisation says the GPU is occupied, not that it's doing fast arithmetic. What caught it was a benchmark of the same model on the same machine three hours earlier, at 51,015 tokens per second per GPU: two numbers about one thing, 6× apart, so one of them was wrong. Benchmark the model alone first, and compare the live loop against it. Then run the evaluator under autocast too, or its numbers won't match training's.

### Step 6: Batches across GPUs: DDP and gradient accumulation

With data-parallel training (DDP), every GPU holds a full copy of the model and reads different rows. After the backward pass the GPUs average their gradients, an all-reduce, so every copy takes the identical step. When the batch you want doesn't fit in memory, accumulate: run several micro-batches, add their gradients, then step once.

```
tokens per step = GPUs × micro × accum × length
2 × 4 × 15 × 4,096 = 491,520
Step Law target   = 478,602   (+2.7%)
```

The micro-batch is set by memory, measured on the real loop. The accumulation count is whatever it takes to reach the target with the GPUs you have: a property of the hardware, never a recipe number. Sync the gradients only after the last micro-batch, not after each one, and don't read a value from the GPU inside the accumulation loop: it makes the CPU wait for the GPU once per micro-batch. Moving one such read out of the loop took 51 waits per step down to 2.

Two traps from the example run. First, the config said accumulation 15, meaning 15 rounds on each GPU. The trainer read it as the total across GPUs and divided by 2. It refused to start, since 15 isn't divisible by 2, and that was the lucky case: on one GPU it would have trained at half the intended batch and said nothing. Now one function turns the total into a per-GPU count and refuses anything that doesn't divide.

Second, sequence length is a batch setting in disguise. Move from 4,096 to 32,768 tokens for a long-context phase without touching anything else and each step holds 8× more tokens, which also moves the LR pairing and Adam's half-life. Every phase sets its accumulation explicitly.

Memory needs the same suspicion. The model alone peaked at 50.5 GiB per GPU; the real DDP loop peaked at 75.1 GiB, 48% more, because of gradient buffers, the data loader, the evaluator's own passes and fragmentation. A model-only figure is a lower bound. Going by it, doubling the micro-batch looked safe and would have run out of memory 20 hours in.

### Step 7: Checkpoints: save everything the next step depends on

A multi-day run will be interrupted. To continue exactly where it stopped, a checkpoint has to hold everything that affects the next step:

```
fp32 weights                  4 bytes/param
Adam m and v                  8 bytes/param
step, tokens seen, LR position
data position for every source
random-number states
clipping and alarm statistics
```

Gradients aren't saved, so a checkpoint is 12 bytes per parameter: 611.8M × 12 = 6.84 GiB, and the file on disk was 6.84 GiB. Save the data position as two numbers, which pass over the data and how far into it, and rebuild the shuffled order from the seed. Storing the order itself would add about 117 MB to every checkpoint at 60B tokens.

Write safely: save to a temporary name, flush it to disk, then rename it into place, and keep the previous checkpoint until the new one is complete. Check disk twice. Before step 1, price the whole schedule and refuse to start if the planned checkpoints need more than 70% of free space. Before each save, refuse if free space is under twice one checkpoint. A step-based default once planned 1.86 TiB of checkpoints for a 1.57 TiB disk; the check refused it on day 0 rather than letting it fail on day 20.

Space checkpoints by tokens, and pack them densely into the decay, where the loss moves fastest: the example kept 13, six of them in the last 20%. The best checkpoint isn't always the last, and you can't choose one you didn't keep.

Each checkpoint also records what produced it: the data's real path (a symlinked folder name isn't an identity), the token counts, the tokenizer's hash, the framework version and the code commit, with a flag if the code had uncommitted changes. A checkpoint that can't name its own data can't be compared with one trained on different data.

Plan your own run. Type in your model, budget and a speed you measured, and see the accumulation, the calendar and the disk:

[[plan]]

### Step 8: Prove resume is exact, not close

Before the long run, kill a short one and resume it, then compare with a run that was never interrupted:

```
                 step-20 loss   grad norm
never stopped      10.4349        9.488
resumed at 10      10.4349        9.488
```

Equal to the last digit, and the gradient norm matching is the stronger signal: a loss can coincide by chance while the optimiser state has drifted. "The resumed curve looks healthy" isn't the test, because a resume that silently restarts the data also looks healthy. It just trains on the wrong text.

Then prove the test can fail. Switch off the data-position restore on purpose and run it again: it missed by 0.71 nats. A check that can't fail proves nothing. Finally, refuse what you haven't tested: a resume onto a different number of GPUs or a changed mixture, or a checkpoint with no data position, raises an error instead of continuing.

### Step 9: Watch the right numbers, and decide when to stop before you start

```
training loss      falls fast, then slowly
held-out bpb       each language falls
gradient norm      noisy but bounded
tokens per second  flat
learning rate      exactly the schedule
```

Report held-out bits per byte per language, and never average them: once an average moved 0.02% while the worst language moved 0.79%. At 5.9B tokens the example read 0.42 and 0.48 for two Devanagari-script languages and 1.17 for English, against floors of 1.31, 1.57 and 4.04.

When one language stalls while the others fall, suspect the data first: a source ran out and is repeating, or a cache went stale. When a number improves too much, suspect the measurement: a 79% overnight "improvement" was a stale token cache paired with a rebuilt text file. Cache keys must include the file's hash.

Throughput doesn't show in the loss at all. A 20% slowdown on a 43-hour run is 9 more hours; on a 30-day run it's 6 days. And loss isn't the product: in one trial a change cost 0.7% in loss and made retrieval 4× worse. A falling loss doesn't prove the model got better at the thing you'll ship.

Write the stop rules before launch, because on day 11, with a curve that looks slightly wrong, judgement is bent by the days already spent:

```
NaN or inf loss          stop, resume
spike not recovered      resume from before it
  in 200 steps
mean rises 3 windows     stop
a language stalls        stop, check the mix
  for 2 evals
speed −20% for an hour   investigate
```

Give each rule a restart budget: two resumes, and a third trigger at the same place stops the run for a decision. And stopping a run never deletes anything: a failed run's log is the best divergence data you'll ever get.

### Step 10: Loss spikes, and the slow climb a spike rule can't see

A loss spike is a sudden jump, from 2.4 to 6 in one step. PaLM 540B had more than 20 in one run; a 65B run spent an extra 30 days on them.

The usual defence is gradient clipping: if the gradient's norm is above c, scale it down to c. But the norm drifts: in the example run it was 4.45 at step 1 and 0.16 by step 13,740. A c fixed on day one clips healthy gradients early and lets a real 10× spike through late. Clip against recent history instead (ZClip):

```
μ  ← α·μ + (1 − α)·g          α = 0.97
σ² ← α·σ² + (1 − α)·(g − μ)²
z  = (g − μ) ÷ σ
if z > 2.5: g → μ + (2.5² ÷ z)·σ
```

Just over the threshold, a gradient is barely touched; a huge outlier is pulled almost back to the mean. Update μ and σ with the norm from before clipping, or a burst of spikes drags the threshold up behind itself. On a healthy run it clipped 0.7% of steps. It's also what makes a higher LR survivable: a 1B model at 3 × 10⁻³ diverged with fixed clipping and trained stably with this.

A spike rule compares each step with the recent average. That can't see the failure that kills runs, a slow climb:

```
spike   3.30 3.31 3.29 5.10 3.32 3.30
climb   3.30 3.31 3.32 3.33 … 3.40
        +0.012% a step, for 500 steps
```

On the climb every step is only 1.0003× the recent average, because the average climbs too. So add a rule about the average itself: alarm when the 100-step mean sits more than 2% above the best mean of the run, three windows in a row. Pick the 2% from measured noise: a single step varied 1.78% between seeds, a 200-step mean only 0.39%, so 2% on a mean is about 5× its noise, and a healthy curve raised zero alarms in 600 steps. The cost is time: on that climb it fires about 500 steps after it starts.

Three details keep the alarms honest. A flagged step never joins its own baseline, or the alarm goes quiet about a problem it just reported. After 25 flagged steps in a row the baseline moves to the new level, because a deliberate change, like a new mixture, shouldn't alarm forever. And the alarms report; they never roll back on their own, since some spikes are deliberate. One limit stated plainly: these thresholds were tested on synthetic curves. The example run had zero spikes, so they've never met a real divergence.

### Step 11: The numbers that were wrong

Before launch, a short audit compared what each part claimed with what it did. Nothing in this list raised an error:

```
the claim            what was true
accumulation 15      per GPU; code read total
peak memory 50.5 GiB 75.1 in the real loop
out of memory        old model still held
network timeout      host name → unusable
                     link-local address
compile = on         flag never read
bf16                 no autocast, 6.3× slower
held-out set         100% inside training data
```

The memory error was the sweep's own cleanup, which freed the cache while the previous model was still held; its message said 313 MB free of 140 GiB, which is memory never handed back, not a model too big. The timeout was the machine's host name resolving to an address nothing could connect to; the fix was one line pinning it to 127.0.0.1. Turning compilation on, once it was actually read, made each step 43% faster and changed the loss by under 10⁻⁴.

The habits that caught them are plain. Read the function you're about to call, not the one you remember. Make a setting that nothing reads stop the program instead of being ignored, and log which value won. Treat model-only speed and memory as lower bounds on the real run. Read the numbers inside an error message before believing its headline. And check the input before the component: in most of these, the part that looked broken wasn't the part that was.

The next post is mid-training and supervised fine-tuning: what the decay phase should read, and how a text predictor becomes an assistant without forgetting what it learned here.

# Building an LLM, part 4: the data
type: lesson
read: 16 min read
excerpt: how to plan, collect, clean, dedup, decontaminate, mix and pack a pretraining corpus, with the formulas to size your own. With live demos.
icon: ti-filter

Part 4 of building a language model from scratch. Part 1 built the tokenizer and part 2 the network; this one is what the network reads. A model can only be as good as its text, and almost every decision here is invisible in the loss curve when it goes wrong.

How much data you need, and of what, is your call: it depends on your model size, your languages and what you can legally get. This post is the method for deciding, and the checks that keep the result honest. The numbers in it are measurements from real pipelines, there to show why each rule exists. Two lines frame it:

```
text to collect  =  tokens needed × bytes per token
passes           =  tokens needed ÷ unique tokens
```

### Step 1: Count in tokens and in bytes

A token isn't a fixed amount of text. How much one covers depends on the language and on how well the tokenizer fits it, so measure it on your own tokenizer before planning anything. On a tokenizer built the way part 1 describes, Devanagari-script text came out at 10 to 12 bytes per token and English at 3.7:

```
1B tokens of a 12-byte-per-token language ≈ 12 GB
1B tokens of English                      ≈ 3.7 GB
```

So a 50% token share for one language and 25% for English can be 6× more text, not 2×. Always check both columns.

Before a "billions of tokens" figure goes into a plan, prove it three ways: encode a sample and measure bytes per token, divide the deduplicated byte count by it, and compare with the token count of the finished shards. If they disagree by more than a few percent, find out why first.

### Step 2: Work out how much you need, then collect

Start from the model, not from the data you happen to have. Part 2's rule of thumb is about 20 training tokens per parameter or more, and step 8 below says how many times each pool can be repeated. Together they give the unique text to find:

```
training tokens D  ≈  tokens per parameter × N
unique tokens      ≥  D ÷ passes you'll allow
bytes to collect   =  unique tokens × bytes per token
```

A 600M-parameter model at 20 tokens per parameter needs 12B training tokens; allowing 2 passes, that's 6B unique tokens, or about 22 GB of English text at 3.7 bytes per token. Do this per language, because the shares differ.

Then list what exists for each pool, in this order of cost:

```
open datasets       download, check licence and quality
web crawl           your own crawler, your own filtering
PDFs and scans      extraction or OCR, then heavy cleaning
translation         a translation model over good English
synthetic           a larger model rewrites good text (step 9)
permission          ask an owner for text you can't take
```

For a well-served language the first line is enough. For a scarce one you'll go down the whole list. In one corpus built this way, a scarce language needed its own crawl of 154,000 pages, 51,475 PDFs, OCR over 68,669 scans and a translation model running at 28,000 output tokens per second.

Write the inventory as a table, one row per source: unique tokens after dedup, bytes per token, licence, and how it was measured. Expect the usable figure to be lower than the raw one: in that corpus, quality triage cut 41B tokens to about 37B.

Every source gets two answers before it's downloaded: are you permitted to train on it, and can you actually get the bytes. "Not yet checked" is not "permitted". The licence is written into the source's folder and travels into every file derived from it, including synthetic rewrites. Sometimes the best source is an email: 26,802 high-quality official press releases were all rights reserved, and one permission request is cheaper per useful token than any crawler.

### Step 3: The pipeline, in order

```
normalise → language ID → quality → personal data
→ licence → exact + near-duplicate removal
→ decontamination → tokenise → mixture
```

The order matters. Language ID runs before dedup so a romanised copy of a text never merges into the native-script pool. Decontamination runs after dedup and before tokenising, so the held-out text is gone from every shard.

### Step 4: Clean, and watch for damage that passes every filter

The obvious problems: text in the wrong script under the wrong label, replacement characters (�) the model would learn to write, and boilerplate like the same menu on 10,000 pages.

The dangerous one looked fine. Old PDFs used fonts that mapped letters to the wrong code points, so extracted text came out as vowel signs with no consonant before them. Every code point was a valid letter of the right script, so every script check passed it, and in one PDF-sourced scrape about 80% of the bytes were this damage. Part 1's fragment-free tokenizer rules can't help either: the text is valid, just meaningless. The fix was a small detector: count vowel signs that don't follow a consonant, drop lines where the rate is high.

After every step, write a per-source table: rows in, kept, dropped, and why.

```
kept fraction = rows kept ÷ rows in
(per source, every build)
```

A source that loses more than a third of itself should stop the build until someone looks. That rule exists because a silent filter once dropped 99.7% of one source while every report still listed it as present. A source that loses nothing is just as suspicious: it hasn't been filtered.

### Step 5: Personal data

Filtering emails and phone numbers isn't filtering personal data. The only readable slice of one source was a set of press notes about investigations: 52% named an accused person, and 95% carried some personal marker. A widely used open-dataset filter kept 97% of them, because it looks for emails and phone numbers, never names. The only safe call was to exclude the whole slice, even though it was the domain text the product needed most. Check what your filter actually looks for before trusting its pass rate.

### Step 6: Remove duplicates, and define them first

Duplicates quietly break your arithmetic. If a document appears 5 times and you train for 2 passes, the model sees it 10 times while a unique one is seen twice. And the "safe number of passes" from published work was measured on deduplicated data.

There are three levels, and they remove very different amounts:

```
              exact   near-dup   docs left
language 1    3.84%    9.08%    27,286,461
language 2    1.05%    1.00%     4,927,839
English       0.11%    2.10%     4,239,058

language 1 started at 31,229,869 docs
```

Exact means byte-identical documents, found by hashing. Near-duplicate means pages that differ only in a date or footer, found with MinHash over word 5-grams. The third level deletes repeated lines from the middle of documents. It's reasonable to skip it on purpose, because it damages the coherence of the text a model is supposed to learn from.

The trap: on one pool, a report said 34% of the data was duplicated, and a second measurement said 3.84%. Both were right. The 34% counted repeated lines; the 3.84% counted whole documents. A percentage about "duplicates" means nothing until you know which kind.

One more detail with a large consequence. The tool hashed with Python's built-in hash(), whose salt changes every run, so two runs on the same pool gave 5.266B and 5.245B unique tokens. A list of things to delete has to be reproducible: pin the seed, and make the tool refuse to run without it.

### Step 7: Decontaminate: protect every number you'll ever report

If evaluation text is in the training data, every score is partly a memory test. One held-out set we built had been sampled from the training pool and never removed from it, so 100% of its lines were in the training data, in every language. Nothing errored. The loss curves looked great.

```
contamination = held-out lines found in training
              ÷ all held-out lines
```

The fix cost almost nothing: 128,780 documents, 0.073% of the pool, skipped by hash. Print the excluded count per language on every build, and treat a zero as suspicious. That 0.073% is a floor, not a ceiling: a document that paraphrases a held-out line still gets through.

Tune the two filters in opposite directions. A false positive in dedup costs one document. A false negative in decontamination costs the validity of every number the model reports.

### Step 8: Mix, and decide how often each pool is repeated

A mixture is a recipe: what share of the training tokens comes from each pool. The language you care most about isn't always the one with the most data, so some pools get read more than once:

```
tokens from pool p = share_p × budget
passes     = tokens from p ÷ unique tokens in p
first-time = 1 ÷ passes
```

How many passes are safe? The careful answer from published work: up to about 4, repeated text behaves almost like new text, and returns fade smoothly after. A 2026 study found a scarce language can be repeated 15 to 20 times if plenty of other data is mixed in alongside it. Repeats still teach less than new text, so every new unique token helps.

Plan your own. Set the model size and tokens per parameter, type in how many unique tokens each of your pools holds and how many bytes a token covers, then move the shares:

[[mix]]

Two rules from experience. Set the repeat factor per source, never globally: one global upsampling factor once re-amplified exactly the duplicates a careful subsample had removed. And "equally good" doesn't mean equal shares: English learns faster from less, because it transfers from code and math. The scarce language has no other source of signal, so it gets the biggest share.

### Step 9: Synthetic data: what helps and what quietly hurts

When a language runs short, a larger model can write more of it, by rephrasing good documents or translating curated English. The numbers that decide how:

```
rephrase high-quality text   +3.4 on a 7B benchmark
rephrase low-quality text    +0.5
best synthetic share         about 1/3, mixed with real
```

Point the generator at your cleanest text, not the long tail. Then cap two things, both learned the hard way on a small model. Cap each generator's share: rows from two generators that shared a layout pulled the model into the wrong template. And count templates, not rows: one dataset had 22,884 rows from only 4 question templates, 5,721 copies each, and the model learns the template, not the content. Every generated row now carries its generator and template id.

Never replace real data with synthetic. Training on your own outputs instead of real data shrinks diversity over generations; adding them alongside real data doesn't. And a model never writes the exam: evaluation sets are always human-written.

### Step 10: Pack documents into rows

A GPU wants rectangles: a batch is rows × sequence length. Documents are ragged. Pad every document to the longest one and most of the GPU's work multiplies zeros. Pack them end to end and cut the stream into rows instead:

```
padding waste  = 1 − Σ lengths ÷ (rows × longest)
packing        = Σ lengths ÷ (rows × row length)
```

Packing creates a leak. By default every token attends to every earlier token in its row, so a document reads the tail of an unrelated one, and the model learns that documents run into each other. A document-boundary mask fixes it, and it's faster, not slower, because the skipped pairs are never computed:

```
causal      attend(i, j) iff j ≤ i
boundary    attend(i, j) iff j ≤ i
                        and doc(i) = doc(j)
```

Change the lengths and the row size:

[[pack]]

Two things should never be split across rows: a multi-step tool trajectory (step 2 depends on step 1's result) and a long-context example, whose whole point is being one long context.

Batch size is counted in tokens, not rows. For example:

```
tokens per step = rows × accumulation × length
4 × 30 × 4,096  = 491,520 tokens per step
steps = D ÷ tokens per step
```

### Step 11: Keep a ledger

Months later someone will ask why one run beat another, and the only honest answer is a record of exactly what each one read. One row per build: paths, measured sizes, hashes, the mixture. Append only. A build directory is never overwritten; a new build gets a new name. If an input is later deleted, the row says so, because that row may be the only record left.

Before training starts, the last check is the one from step 1: count the tokens in the finished shards and compare them with the plan. The next post is the training run itself.

# Building an LLM, part 3: special tokens and tool calls
type: lesson
read: 13 min read
excerpt: how a model marks turns, calls tools and reads their results, and why a user can't fake any of it. With a live forgery demo.
icon: ti-braces

Part 3 of building a language model from scratch. Part 1 reserved slots at the end of the vocabulary; this post is what goes in them, how a model calls tools through them, and how to stop anyone else from using them.

A chat model reads one long sequence of tokens. Everything that makes it a chat, who is speaking, where a turn ends, when the model is calling a tool and when it is reading the answer, has to be written into that sequence. Special tokens are how.

```
ordinary token   any text can produce it
                 "tool" "_" "call"
control token    no text can produce it
                 <|tool_call|> = id 32,709
```

### Step 1: Reserve the slots before training

How many you need depends on what your model will do; the layout is what matters. A layout that works: a block of 64 at the very end of the vocabulary, here ids 32,704 to 32,767 for a 32,768-entry vocabulary. Fifteen have names; 49 are spare for features you haven't thought of yet.

```
32,704  <|bos|>            start of sequence
32,705  <|endoftext|>      end of a document
32,706  <|pad|>            padding
32,707  <|im_start|>       a turn starts
32,708  <|im_end|>         a turn ends
32,709  <|tool_call|>      the model asks a tool
32,710  <|/tool_call|>
32,711  <|tool_result|>    the tool answers
32,712  <|/tool_result|>
32,713  <|tools|>          tool schemas
32,714  <|/tools|>
32,715  <|passage|>        retrieved text
32,716  <|/passage|>
32,717  <|think|>          scratchpad, discarded
32,718  <|/think|>
32,719  <|reserved_0|>     … to 32,767: 49 spare
```

For scale, Qwen3 ships 14 named control tokens and Gemma 4 ships 24. Name what you need now and reserve the rest.

Why now and not later? A tag added after the vocabulary is frozen gets cut into ordinary pieces: <, tool, _, call, >. Then there's no single signal for it, and anyone can type it. Putting the block after the merges, rather than before, means a smaller vocabulary is an exact prefix of a larger one plus the same block, so the ids never move.

### Step 2: The template: who is speaking

Every conversation is rendered into the same shape. The role is ordinary text after the start token; the boundaries are control tokens:

```
<|im_start|>system↵ prompt
   <|tools|>[schemas]<|/tools|> <|im_end|>
<|im_start|>user↵ message <|im_end|>
<|im_start|>tool↵
   <|passage|>retrieved text<|/passage|> <|im_end|>
<|im_start|>assistant↵ <|think|>scratch<|/think|>
   <|tool_call|>{"name":…,"arguments":{…}}
   <|/tool_call|> <|im_end|>
<|im_start|>tool↵
   <|tool_result|>{…}<|/tool_result|> <|im_end|>
```

### Step 3: How a tool call actually happens

The model never runs anything. It writes text, and code around it decides what that text means:

```
1. model writes tokens until <|/tool_call|>
2. harness stops it, takes the ids in between
3. parses them as JSON, checks the schema
4. runs the tool, wraps the answer in
   <|tool_result|> … <|/tool_result|>
5. appends that turn, model continues
```

<|tool_call|> is the only token that crosses from the model into code that does things. Everything about safety follows from protecting it.

Step 3 also checks the call before running it. The tool name must come from a closed list, and entity arguments must exist. Both are enforced twice: at generation, by masking every token that can't continue a valid call, and again before execution.

```
logits[t] = −∞
for every token t that can't continue a valid call
```

### Step 4: Make tool calls cheap to write

A tool call is JSON: braces, quotes, colons, snake_case names. A tokenizer trained only on prose has no good tokens for any of it, so a call breaks into nearly one token per character or two. That costs three ways: schemas sit in every system prompt and eat context, every extra output token is another forward pass, and a call must be character-exact, so more tokens is more chances to get one wrong.

The fix is in the tokenizer's training sample: 5 to 8% code, JSON and tool schemas, kept under its own label and scored on its own held-out split. The number grouping from part 1 helps too: right-to-left groups of three moved JSON from 3.48 to 3.77 bytes per token.

### Step 5: Teach it, and grade only what it must write

The model learns the format from examples. But it should be graded only on what it has to produce, never on the prompt, the schemas or the retrieved text. A mask does it, and the denominator is where the bug hides:

```
L = − Σ mᵢ · log p(xᵢ | x<ᵢ) ÷ Σ mᵢ
mᵢ = 1 if the token is graded, else 0
```

Divide by the sequence length instead of Σ mᵢ and every example is weighted by how much of it is graded, which nobody chose:

```
record                 tokens  graded  weight
short conversation         22       7    32%
tool call + schemas      ~400     ~80    20%
answer from 5 passages  ~1,600    ~45   2.8%
3-step tool use          ~900    ~150    17%
```

The answer from retrieved passages, the skill the tools exist for, would train at 2.8% strength. The model would learn tool calls fine and quietly fail at using what they return. A sanity floor is worth knowing too: a model that guesses uniformly over 32,768 tokens has a loss of ln 32,768 = 10.40. A loss above that is a bug, not a bad model.

### Step 6: The attack: text that looks like a control token

If the tokenizer turns typed text into control ids, a user can write their own turns. This is the most common way chat templates are built, and it is broken:

```
template = "<|im_start|>user\n" + message
         + "<|im_end|>"
ids = encode(template, allowed_special=True)
→ the message can now emit control ids
```

A 2026 audit of 256 deployed chat tokenizers found 100% forgeable. With the recommended flag turned on, 56.6% still were, because the flag covered the turn tokens and missed the tool and reasoning ones. A first version of our own, which rendered control tokens as strings, accepted 18 of 18 forged calls.

Pick an attack, edit the text, and compare the two ways of building the same conversation:

[[forge]]

### Step 7: Three rules that close it

First, content never passes through the special-token path. The renderer builds token ids directly: control ids are spliced in as integers, and every piece of text goes through encode(text), which cannot emit a control id. There's no flag to set wrong, because the flag doesn't exist in the serving code.

Second, the parser is strict. A call missing its closing token is dropped, never repaired:

```
lenient  <|tool_call|> … (<|/tool_call|> or end)
         → fires a half-written call
strict   <|tool_call|> … <|/tool_call|>
         → no closing token, no call
```

This sounds pedantic until you learn that two shipped parsers for the same model disagreed on the same bytes. Whether a call fired was decided by the harness, not the model.

Third, the 49 spare tokens are masked at generation and never trained. Untrained embeddings sit in a strange corner of the vector space, and published work shows they push a model off its rails. So the model can't emit them and text can't produce them:

```
logits[32,719 … 32,767] = −∞
→ 49 of 64 control tokens can never be produced
```

### Step 8: Test it with no model at all

These are properties of the code, not scores the model earns, so they're tested without a model. A model with random weights must pass exactly the same tests, and that's the point.

```
attack                               accepted
fake system turn                         0
user-typed tool call                     0
injection via a retrieved page           0
forged tool result                       0
closing the reasoning channel early      0
forgery mixed with a second script       0
untrained reserved token                 0
truncated call                     dropped
```

Then the tools themselves: 4,000 randomly generated hostile tool calls. 3,591 were rejected, 409 ran, and five invariants held at zero: no unknown tool executed, no unknown entity accepted, no fact shown without a source and date, no fabricated value, no crash.

Three more tests cover what no metric sees. Look-alike characters that normalise to the same string must not become control ids. A zero-width space inside <|im_end|> must not reassemble into one. And every tool call's JSON must decode back byte for byte, because an argument off by one character is a different call.

### Step 9: What it buys

The model can be wrong. It can pick the wrong tool, or the right tool with a bad argument, and the schema check and the invariants catch most of that. What it can't be is tricked by the text it reads into believing someone else's turn, call or result is real, because no text can produce the tokens that mark them.

The next post is the data the model is trained on.

# Building an LLM, part 2: inside the model
type: lesson
read: 15 min read
excerpt: what each part of a model does and costs, with the formulas to count parameters, memory, FLOPs and speed for your own shape. With live demos.
icon: ti-stack-3

Part 2 of building a language model from scratch. Part 1 was the tokenizer; this one is the network that reads its tokens.

The tokenizer decides how many tokens a piece of text costs. The model body decides what each of those tokens costs to process. You pay the product of the two, on every request.

This post follows one token through a model and shows how to count what every part costs. The shape is your choice; the formulas work for any. To keep the arithmetic concrete, the worked numbers use one example shape, 28 layers and 1,280 wide, which comes to about 612M parameters. Step 7 lets you set your own.

```
cost of a request = tokens × cost per token
cost per token  ≈  2N FLOPs to run, 6N to train
(N = parameters)
```

### Step 1: Ids become vectors

The model receives a grid of integers: B sequences of T token ids, shape (B, T). Each id selects one row of the embedding table, a matrix with one row per vocabulary entry and d columns. Now every token is a list of d numbers, shape (B, T, d).

```
embedding = V × d = 32,768 × 1,280
          = 41,943,040 parameters (6.9%)
```

At the other end the model must turn a vector back into a score for every vocabulary entry. That needs a d × V matrix too. Most small models reuse the embedding table for it (weight tying), which saves another 41.9M parameters, about the size of two whole blocks.

### Step 2: A stack of identical blocks

The vectors pass through 28 blocks. Each block does the same two things, wrapped the same way:

```
x = x + mixer(norm(x))   tokens talk to earlier ones
x = x + ffn(norm(x))     each token on its own
```

The shape stays (B, T, 1,280) the whole way: blocks refine the vectors, they never resize them. The mixer is the only place tokens see each other. The x + … is the residual: each block adds a correction to what was there instead of replacing it. A block that has learned nothing passes its input straight through, and the gradient has a direct path from the loss to the first layer. That's why a stack of dozens of layers trains at all.

One rule holds everywhere: position t may only use positions up to t. Otherwise training would let the model read the answer.

### Step 3: Attention, the first kind of mixer

For each token, attention makes three vectors: a query (what it's looking for), a key (what it offers) and a value (what it passes on if chosen).

```
score_j  = q · k_j ÷ √d_head   each earlier j
weight_j = softmax(score)_j    sums to 1
output   = Σ weight_j × v_j
```

The width is split into heads that attend separately: 1,280 = 10 heads × 128. Queries need all 10 heads. Keys and values can be shared, so the example keeps only 2 KV heads, each serving 5 query heads. That's grouped-query attention (GQA), and it costs almost no quality.

```
q  1,280 × 1,280   = 1,638,400
k  1,280 × 256     =   327,680      (2 KV heads × 128)
v  1,280 × 256     =   327,680
o  1,280 × 1,280   = 1,638,400
one attention layer = 3,932,160 parameters
```

Attention doesn't know word order by itself. RoPE rotates each pair of query and key dimensions by an angle proportional to the token's position. When q and k meet in the dot product, only the difference in their positions survives, so the model sees relative distance.

The real cost is at generation. Each new token has to attend to every earlier token's key and value, so they are stored: the KV cache. It grows with every token:

```
KV per token, per layer
  = 2 (K, V) × 2 heads × 128 × 2 bytes = 1,024 bytes
with GQA, 14 attention layers   →  14 KiB per token
without GQA (10 KV heads)       →  70 KiB per token
```

### Step 4: Mamba-2, the second kind of mixer

A recurrent mixer doesn't keep every past token. It keeps one fixed-size state and updates it as each token arrives:

```
state_t  = a_t × state_t−1 + B_t × x_t
           forget a little, write the new token in
output_t = C_t × state_t
           read out what's needed
```

In Mamba-2, a, B and C are computed from the current token, so the layer decides token by token what to keep. Training stays fast because the recurrence can be computed in parallel chunks, and its cost grows linearly with length, where attention's grows quadratically.

```
inner width = 2 × 1,280 = 2,560  →  40 heads × 64
state per layer = 40 × 64 × 128 × 2 bytes
                = 0.63 MiB, at any context length
one Mamba-2 layer = 10,223,480 parameters
```

The catch: a fixed-size state has to compress the past, so it's weaker at exact recall, like copying an id, a number or a name from far back in the prompt. Retrieval and tool use depend on exactly that.

### Step 5: Mix the two

So use both: Mamba-2 layers for cheap, long memory and some attention layers for exact lookback. How many of each is a real decision, and worth measuring rather than guessing. Published quality, plus speed measured on one GPU:

```
                    1 : 1             1 : 5
vs dense, loss      −0.025            −0.015
vs dense, accuracy  +2.0              +1.3
speed at 4,096      baseline          3.1% slower
KV cache            baseline          3.8× smaller

quality: published, 1B scale. speed: measured
at equal parameter count.
```

So the choice follows from how the model will be used. 1:5 wins only on the KV cache, which matters when you serve long contexts. If you train at short context and aren't serving yet, 1:5 costs 3.1% of every training step for a benefit you never collect, and 1:1 is the better pick. If long-context serving is the point, take 1:5.

Two traps either way. Asking for 1 attention layer in every 6 at 28 layers gives 28 ÷ 6 = 4 attention layers: 1:6, not the 1:5 it reads as. And don't put attention first: the published hybrids keep layer 0 recurrent. A 1:1 pattern over 28 layers, A for attention and m for Mamba-2:

```
m m A m A A m A m A m A m A A m A m A m A m A A m A m m
```

Move the context length and watch what each design holds in memory for a single conversation:

[[kv]]

### Step 6: The feed-forward network, where most parameters live

After the mixer, each token goes through a feed-forward network on its own. The common choice today is SwiGLU: two projections up to a wider space, one gating the other, then one back down.

```
ffn(x) = W_down( silu(W_gate · x) ⊙ (W_up · x) )
3 × 1,280 × 3,456 = 13,271,040 per block
× 28 blocks        = 371,589,120 = 60.7% of the model
```

The inner width 3,456 is 2.7 × 1,280, inside the usual SwiGLU range, and a multiple of 128 so the GPU multiplies it in whole tiles.

Before each mixer and each FFN, RMSNorm rescales the vector so the numbers stay in a range where training neither explodes nor dies out:

```
norm(x) = x ÷ √(mean(x²) + ε) × g
g is learned, one value per dimension
57 norms × 1,280 = 72,960 parameters
```

Initialisation matters too. Weights start small and random, and each block's output projection is scaled down further, so 28 residual additions don't blow up at step one. One small trick worth stealing: tokens that mean the same thing in two writing systems, like digits in two scripts, can start with copied embeddings, so the model doesn't have to discover that from data.

### Step 7: Count it

Every number above adds up to the model's size. Make your code check it: build the model, count its parameters, and fail if the count differs from the formula by a single one.

```
embedding    32,768 × 1,280            41,943,040     6.9%
attention    14 × 3,932,160            55,050,240     9.0%
Mamba-2      14 × 10,223,480          143,128,720    23.4%
FFN          28 × 13,271,040          371,589,120    60.7%
norms        57 × 1,280                    72,960     0.0%
total                                 611,784,080
```

Now pick your own shape and see where the parameters go:

[[shape]]

Try all attention at 28 layers: the model gets smaller, because an attention layer has 2.6× fewer parameters than a Mamba-2 layer. Try a 131,072 vocabulary: the embedding becomes over a fifth of the model.

### Step 8: Size the model to the data, not the reverse

The size of a model isn't a goal on its own. A model needs roughly 20 training tokens per parameter or more, and repeated text stops helping after about 4 passes, so the data you can actually get sets the ceiling:

```
max training tokens D = unique tokens × passes (≤ ~4)
max parameters N      ≈ D ÷ 20
```

Count the unique tokens before you design the model, not after. It's easy to get this backwards. Say you have 11B unique tokens. A 2B model would see 5.5 tokens per parameter, which is under-trained however good the code is. At about 2 passes (23B tokens), the shape above gets 37.6 tokens per parameter instead. Shrinking the model to fit the data is the right call, and part 4 shows how to count what you have.

### Step 9: What one training step costs

Training costs about 6 FLOPs per parameter per token: 2 for the forward pass, 4 for the backward. Attention adds a part that grows with context, and the output head adds its own:

```
6 × 569,841,040 (non-embedding)      3.42 GFLOP
attention, 6 × 4,096 × 1,280 × 14    0.44 GFLOP
output head, 6 × 32,768 × 1,280      0.25 GFLOP
per training token                   4.11 GFLOP
whole run, × 23.0B tokens            9.5 × 10¹⁹ FLOPs
```

Memory for training, with mixed precision and the AdamW optimiser, is about 16 bytes per parameter: bf16 weights and gradients (2 + 2), fp32 master weights (4), and Adam's two moments (8). For the 612M example that's 9.8 GB, yet its measured peak was 50.5 GiB per GPU at a batch of 4 × 4,096 tokens. The other ~41 GiB is activations, the values saved for the backward pass, which grow with batch × context × layers.

### Step 10: Measure the speed, don't assume it

The calendar is made of tokens per second, so measure it on your real shape, on your real card. For the example shape on H200 GPUs:

```
one GPU, before compiling    50,947 tok/s   25.1%
two GPUs, torch.compile     ~147,800 tok/s  ~36%
(% of peak, per GPU. compile alone: 43% faster,
loss changed by 9 × 10⁻⁵)
```

Utilisation (MFU) is achieved FLOPs divided by the GPU's peak: 74,000 tokens/s × 4.11 GFLOP ≈ 303 TFLOPS against 835 peak. Nobody gets near 100%; 30 to 45% is a good run.

Three checks worth running before any multi-day job:

- Make sure the GPUs run at the same speed (here they matched within 0.17%). In data-parallel training every step waits for the slower card, and a slow card never shows up in the loss curve. The run just finishes later.
- Time the gradient sync. Here it moved 2.28 GiB per step and took 0.5% of step time, so the interconnect wasn't the bottleneck at this size.
- Know what broken looks like. The same code with one missing autocast ran at 8,192 tokens/s while the GPU reported 100% busy.

Then the calendar is plain division:

```
steps   = D ÷ tokens per step
time    = steps × seconds per step
example: 46,793 × 491,520 = 23.0B tokens
         46,793 × 3.33 s ≈ 43 hours on 2 GPUs
```

The next post is about the special tokens from part 1, and how a model calls tools through them.

# Building an LLM, part 1: the tokenizer
type: lesson
date: Dec 2026
read: 16 min read
excerpt: the ten decisions behind any tokenizer, in order, from raw bytes to a frozen file, with the numbers that settle each. With live demos.
icon: ti-abacus

Part 1 of building a language model from scratch: the tokenizer. Later parts cover the network, the data, training and tool use.

A language model never sees text. It sees integers, and the tokenizer decides what each integer stands for. That decision is made once, before training, and it can't be changed afterwards without throwing the model away.

These are the ten decisions every tokenizer makes, in the order to make them. Your vocabulary size and your languages are your call; each step gives the formula or the test that decides it. The numbers come from building and measuring a multilingual tokenizer, and the examples lean on non-Latin scripts because that's where the usual defaults break first. Two lines frame every step:

```
cost of reading text  ∝  number of tokens
number of tokens  =  bytes of text ÷ bytes per token
```

Each step below either raises bytes per token, or protects something that matters more than it.

### Step 1: Decide what to count, characters or bytes

A tokenizer starts from a base alphabet and builds upward. Start from characters and anything outside your alphabet is lost. In our tests a character-level vocabulary silently dropped 100% of an unseen script, 29% of emoji and 7% of code. Start from the 256 possible bytes and anything can be written down, because every text is bytes.

On real text the two were within 2% on compression, so compression didn't decide it. Being able to represent any input did. Go byte-level.

The price shows up straight away. In UTF-8, an English letter is one byte, a Greek or Cyrillic letter two, and a Devanagari, Tamil or Thai letter three.

[[bytes]]

That 3× is the debt the rest of the tokenizer has to pay back by merging.

### Step 2: Normalise before anything else

The same visible text can be stored as different sequences of code points. If the tokenizer sees two encodings, it learns two tokens for one thing, and the model has to learn they mean the same.

Standard NFC normalisation is load-bearing: it rewrote 71% of Bengali lines and 43% of Gurmukhi lines in our corpus. It isn't enough on its own. 60% of one Malayalam letter class used an older encoding that NFC leaves alone; fixing it raised that script's bytes per token by 13.5%, more than any clever algorithm did. One Devanagari letter had two encodings that render identically, and 12% of occurrences used the rarer one, sharing zero token ids with the other.

Don't strip everything invisible. The zero-width joiner changes how Devanagari renders, and stripping it scored better on our metrics while corrupting the text. We strip only real junk (zero-width space, byte-order mark, soft hyphen), and the normaliser is frozen with the tokenizer so training and serving can never disagree.

### Step 3: Decide where words end

Before any merges are learned, text is cut into pre-tokens, and merges never cross them. Most tokenizers do this with a regular expression inherited from GPT-2, where a word is a run of Unicode letters, \p{L}.

In scripts with combining marks, such as Devanagari, Tamil or Thai, vowel signs are marks (\p{M}), not letters. So that pattern cuts words in half before training has even started. Compare it with a rule that keeps letters and their marks together:

[[pretok]]

You don't need a regex at all. A small scanner over Unicode categories does the job, and it's easier to reason about than a pattern nobody wants to touch.

One bug here cost more than most features gained. A space should belong to the word after it. Our first version dropped the space after punctuation and emitted it as a lone token: 6.7% of held-out tokens were lone spaces. Attaching the space, with the same merges, cut 4.7 to 6.7% of all tokens, depending on the language.

### Step 4: Decide how numbers are cut

Numbers are text too, and how they're cut decides whether a model can do arithmetic.

[[digits]]

Cut from the left and place value depends on the length of the number: the first chunk of 1250000 is 125, of 125000 it's also 125, and they mean different things. Cutting from the right keeps each chunk's place value stable; on simple arithmetic, published results moved from 75.6% to 97.8% accuracy just by switching direction. Single digits avoid the question entirely, and they also stay out of the way of regional grouping conventions, where the same number is written 1,250,000 or 12,50,000.

Left-to-right is often there by accident, a library default nobody chose. Check yours. Between the two good options, single digits and groups of three from the right tied on model quality in a 350M-parameter test, and right-to-left groups made structured text like JSON 8% cheaper. If your model will write JSON or tool calls, that tips it.

Make a token that holds a digit hold nothing else. Without that rule, one vocabulary we trained had tokens like ",1" and a word glued to a digit. Banning them cost 0.03% compression.

### Step 5: Learn the merges

BPE, the algorithm almost every modern tokenizer uses, is short enough to describe in one sentence: count every pair of neighbouring tokens, merge the most frequent pair into a new token, and repeat until the vocabulary is the size you want.

[[bpe]]

Each merge adds one entry to the vocabulary and removes some tokens from the text. Early merges remove a lot, later ones less and less. That curve comes back in step 7.

Two details the one-sentence version hides. First, ties. When two pairs have the same count, nothing in the algorithm says which to take. On real text, 46% of merge steps had a tie at the top. Two correct implementations agreed for 34 merges, then diverged, and finished with 142 of 144 tokens in common. That's where the noise floor in step 9 comes from:

```
two correct BPE implementations differ by 1–2%
→ a gap under ~2% is not a result
```

Second, whose text decides. "Most frequent" is counted over the whole corpus, so every merge is a vote and every language votes with its byte count. At V = 16,384 on ten scripts, the worst-served one got 5.72 bytes per token and the best-served 8.22: the same sentence cost 1.44× more tokens in one than the other. Counting pairs per language and always merging for whichever is currently worst served (parity-aware BPE) gave:

```
worst-served   5.72 → 6.60   +15.4%
best-served    8.22 → 7.40   −10.0%
mean           7.16 → 7.07    −1.2%   (noise)
spread         1.44× → 1.12×
```

It's worth building and leaving switched off. Equal compression is fairer, but it's only better if every language's ideal compression is the same, and step 7 shows it isn't. A fairer tokenizer and a better one are different claims, and the second needs a model trained on it.

We implemented BPE, Unigram, SuperBPE and a script-aware BPE from their papers, in one 1,298-line file with no tokenizer library, because the model ships somewhere licences are checked. That also meant finding our own bugs: our first Unigram deleted 318 of 361 characters from the vocabulary and still passed a round-trip test. Since then a tokenizer has to be lossless and able to represent every piece of its own output.

### Step 6: Stop merges from breaking characters

Working on bytes has a trap. BPE will happily merge the first two bytes of a three-byte character, creating a token that is part of a letter and means nothing. 383 tokens, 1.2% of our vocabulary, were fragments like that. GPT-4o ships 874.

The fix is one rule: a merge must produce whole characters, or the start of exactly one character. After it, zero fragments, and compression went up from 8.136 to 8.220 bytes per token, because the wasted slots became useful merges.

Scripts built from clusters need one more step. What a reader sees as one letter, a grapheme cluster (an akshara, in Brahmic scripts), is often several code points: a consonant, a virama, another consonant, a vowel sign. Plain BPE cuts inside those freely. Allowing merges only inside one akshara, or across whole ones, brought letters cut mid-cluster from 5.44% down to 0.61%, for 0.8% less compression.

Superwords, tokens that cross word boundaries, are the other option. They reach the same compression with a smaller vocabulary, but measure them on your own text before adopting them: on ours the gain was +5.6%, far below the +33 to 48% published for English, so plain merges stayed.

### Step 7: Choose the vocabulary size

The vocabulary size, V, looks like a tuning knob. It's a dimension of the network, and it costs in three places.

Every token id needs a vector, so the model keeps one row per entry:

```
embedding parameters = V × d          (d = model width)
```

To predict the next token, the model scores every entry: a d × V multiply on every token it ever generates.

And the payoff: bigger V, longer pieces, fewer tokens. A model with N parameters costs about 2N operations per token, so:

```
FLOPs per byte ≈ 2N ÷ B          (B = bytes per token)
```

These are real measurements: plain BPE trained at four sizes on nine non-Latin scripts, scored on held-out text. Sizes between them are interpolated, and the slider moves in steps of 128 because GPUs multiply in tiles of that size.

[[vocab]]

Every doubling buys less. For Devanagari text, 8K to 16K to 32K to 64K raises bytes per token by 15%, then 12%, then 9%, while the embedding table doubles each time. Scripts don't move together either: at 32,768, Tamil gets 9.4 bytes per token and Odia 6.6.

And more compression isn't always better. A study that trained 988 models found an optimal compression rate per language: 3.71 bytes per token for English, 8.09 for the one Devanagari language measured. Past it you buy a cheaper bill and a worse model. Plain BPE at 65,536 is already past it in our sweep.

Which size wins depends mostly on serving: small batches on one device point to around 32K, a high-throughput datacentre to 131K or more. Quality is nearly flat across a wide range, so the cost you care about picks the answer.

### Step 8: Reserve the control tokens

A model also needs tokens no text can produce: end of text, start of a turn, the start and end of a tool call. Reserve a block for them, say 64, at the very end of the vocabulary. The encoder never emits them from ordinary text, so a user can't type their way into one.

Three reasons they're reserved now rather than later. Without an end-of-text token, our first test glued documents together. Putting them at the start would shift every merge id. And tokens added only at fine-tuning have untrained embeddings at exactly the moment they matter. The next post is about these.

### Step 9: Judge it properly

Compression is a proxy, never the verdict. To compare tokenizers on model quality you need a score that doesn't depend on the tokenizer. Perplexity is measured per token, so it fails: on the same text it went from 44 to 4,573 across vocabulary sizes. Bits per byte divides the same surprise by the raw bytes, and stayed between 1.57 and 1.79.

```
bits per byte = total bits of surprise ÷ bytes of text
```

One more number shows up in tokenizer papers: Rényi efficiency, how evenly the vocabulary is used. A vocabulary where a few tokens do all the work and thousands are near-dead scores low:

```
H_α(p) = 1/(1−α) · log Σ pᵢ^α
efficiency = H_α(p) ÷ log V
α = 2.5, the value validated against model quality
1.0 = every token used equally
```

Never read it alone: shrinking V raises the score without the tokenizer getting any better.

Every number also needs anchors: a floor of 1 byte per token (the tokenizer adding nothing), a ceiling at the published optimum, and a noise floor of 1 to 2%. A 1.5% win is not a win.

Then the tests that metrics can't see: byte-exact round trips on 35,280 lines, zero fragment tokens, the same output every run.

### Step 10: Freeze it

The vocabulary adds up exactly, and it's worth writing the sum down:

```
V = 256 bytes + learned merges + control tokens
example: 32,768 = 256 + 32,448 + 64
```

Before freezing, put your per-language bytes per token next to the ceiling from step 7 and print a flag when you're past it. Being past it isn't automatically wrong, since the published optimum was fitted on a different setup, but it means compression can't pick the winner. Train small models on the candidates and compare bits per byte.

Then pin it. Store the file's SHA-256 hash, and make the training code refuse to load a checkpoint made with a different one. Stamp the normaliser and pre-tokenizer versions inside the file for the same reason. From here on, changing the tokenizer invalidates every training shard and every checkpoint, so it doesn't change.

# What building an agent platform for lenders taught me
type: lesson
date: Nov 2026
read: 3 min read
excerpt: seven rules for agents that touch money, learned in production rather than from a framework's docs
featured: yes

1. A prompt is not a control. "Respect the user's branch" in a prompt protects nothing. Rewriting every query to the rows they may see does.

2. A model instruction is not a gate. Told to return null when unsure, the model wrote plausible wrong SQL on 3 of 6 questions. Refusal has to live in code.

3. Show outcomes from tool state, never from the model's text. A guardrail blocked a call, and the model still said "queued for your approval".

4. Never auto-retry a write. A duplicate financial effect is worse than a failed one.

5. Refusing is a feature. On should-refuse questions, a matcher that refused 10/10 beat one that served 2 wrong numbers. In banking, a wrong number is the worst answer.

6. Test with real queries, not just the benchmark. Two silent recall bugs (an AND-ed search, a pgvector limit of 40) only showed up on real traffic.

7. Keep the negative results next to the wins. A router that was built and measured but not merged is a decision someone won't have to re-make.

# Moving a live agent runtime onto Google ADK
type: debugging
date: Nov 2026
read: 2 min read
excerpt: a framework upgrade that made routers silently disappear

A feasibility trial passed 4 of 4 scenarios: ADK driving self-hosted Gemma with native tool calls, sub-agent transfer, guardrails and workflows. The live agents service then moved onto ADK behind a feature switch.

The trap: ADK pulls in Starlette 1.x / FastAPI 0.165, which keep included routers nested, so code that walked the flat route list to add path aliases and client scoping silently matched nothing. Fix: a separate virtualenv with the app's web stack re-pinned last, and a one-file supervisor rollback kept beside it.

One more trap: ADK's sync runner starts a thread without the caller's context (client, user, deadline, trace), so the runtime now runs it in a thread carrying a copy of that context.

# A dial of thousands that blocked the whole console
type: debugging
date: Nov 2026
read: 2 min read
excerpt: post-call analysis ran inside the shared web thread pool

Post-call webhooks ran several model calls inside the shared 40-thread pool. A dial of thousands filled it: the dialer saw nginx 499s and retried, which added more load, and every other request, the console included, queued behind it.

The fix: the webhook saves the event and answers at once, a dedicated 8-worker pool runs the analysis, and a periodic sweep picks up work a restart left half done. No new status or table was needed.

# "A model instruction is not a gate"
type: debugging
date: Nov 2026
read: 2 min read
excerpt: told to return null when unsure, the model wrote plausible wrong SQL on 3 of 6

A view reader was instructed to return {"view": null} when it couldn't answer. Instead it returned plausible but wrong SQL on 3 of 6 questions: a column that doesn't exist, raw rows instead of an aggregate.

Moving refusal into code-side checks made it 6/6 right.

The same lesson showed up in an agent-framework trial. A guardrail blocked the call-preparation tool, and the model still replied "the call has been queued for your approval". So outcomes are now shown from tool state and audit records, never from the model's text.

# Two silent recall bugs in hybrid search
type: debugging
date: Nov 2026
read: 2 min read
excerpt: an AND-ed tsquery matched 3 of 14,772 chunks; pgvector quietly returned 49 of 100

Hybrid retrieval was losing recall without any error.

First: websearch_to_tsquery ANDs every bare term, so one real query matched 3 of 14,772 chunks. The fix was an OR mode.

Second: pgvector's hnsw.ef_search defaults to 40, so LIMIT 100 quietly returned 49 rows.

Both were found by running real queries, not the benchmark.

# When every search API closed its free tier
type: lesson
date: Oct 2026
read: 2 min read
excerpt: Bing retired, Google closed to new users, Brave dropped free, so I self-hosted SearXNG

An assistant needed live web search. During the project every hosted search API closed its free tier: Bing's API was retired, Google Custom Search closed to new customers, and Brave removed its free tier. A one-engine scraper got blocked.

The fix was to self-host SearXNG, a metasearch proxy that queries public engines and rotates between them. It's bound to localhost only, with JSON output enabled. That option is off by default for a reason: on a public instance it's an open scraping proxy.

Not glamorous, but it's the kind of constraint that decides whether a product works.

# A 3M-parameter probe settled what 4B-parameter runs couldn’t
type: debugging
date: Sep 2026
read: 3 min read
excerpt: the LLM was ignoring the audio, and a tiny CTC head proved the front-end was fine

A speech design fed Mimi audio latents through a projector into Qwen3-4B. It learned the format and the emotion-to-strategy mapping. But transcript CER sat at ~0.78, identical with silent or shuffled audio. The model wasn't listening.

Was it the audio features or the LLM? A 3M-parameter CTC probe read the speech from the same features at CER 0.20–0.30. The front-end was fine; the LLM was ignoring it. The audio benefit was measured at 0.000 nats.

The rule I kept: a teacher-forced text metric can't validate audio grounding. Run free generation with causal controls.

# Building an eval that refuses to give a verdict
type: lesson
date: Oct 2026
read: 2 min read
excerpt: bpb and cloze moved <1% while free-form output fell 9.9×

After mid-training, the model's free-form output in its main language collapsed: words in that language's script per sample fell from 20.7 to 2.1. The two standard gates, cloze and bits-per-byte, stayed flat.

Instead of guessing between two hypotheses (the new data mixture, or re-raising the learning rate), I ran a control arm with the same LR, budget and seed, swapping only the mixture back. Everything recovered. The mixture caused it.

Then I built a new instrument with two separately measured noise floors, plus a rule that it refuses to return a verdict on any gap below 3× noise. It also states its own power: resolving a 3-point effect would need ~9.7 GPU-hours per arm, so a smaller budget gets "can't tell", not a guess.

# Eight things I’d tell myself before training a model
type: lesson
date: Oct 2026
read: 3 min read
excerpt: learned the expensive way across speech, tokenizers and a from-scratch LLM
featured: yes

1. A model that scores 0.94 may just be recalling its training set. Check that the held-out split really is held out.

2. Fix the instrument before the model. In two separate projects, the first thing wrong was the metric.

3. Teacher-forced metrics can't prove grounding. Use causal controls: zero, shuffled and swapped input.

4. Small probes beat big experiments. A 3M-parameter CTC head settled in minutes what 4B-parameter runs couldn't.

5. Silent failures are the worst: a dead judge returning null, exit-0 on empty input, a server silently falling back to a default model, truncated downloads. Make each one fail loudly.

6. SFT forgets without replay. On a 34M model: +8.7–13.2% BPB without replay, +1.1–2.9% with 25% replay.

7. Finish measuring the corpus before choosing the model size.

8. Report per language, never averaged, and ship every number with its floor, ceiling and noise.

# Five components rebuilt. None was the bug.
type: debugging
date: Oct 2026
read: 2 min read
excerpt: web search returned junk because it was sent the user's raw question, not keywords

Web search was returning junk: exam-result pages, job listings, worse. So a stemmer, a reranker, a passage extractor, an OCR filter and a judge were all rebuilt. All were worth having. None was the bug.

The search engine was being sent the user's raw question, a full conversational sentence in a non-English language, instead of keywords. Measured over three runs each, top 20: the raw question got 50% results from the trusted domains, and the one site holding the answer appeared 0 times. As keywords: 75% trusted, and the answering site appeared 6 times.

The page with the answer was never in the result list to be ranked, read or judged. So every downstream fix was correct, and none of them could have worked.

It became a written rule: measure the input before fixing the component. The pattern held in four of five pre-launch bugs.

