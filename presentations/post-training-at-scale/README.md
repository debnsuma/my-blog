# Post-Training At Scale, the deck

Slides for the AI Dev session *Post-training at scale: engineering the RL loop for LLMs*.
Online at <https://debnsuma.github.io/my-blog/presentations/post-training-at-scale/>.
30 slides, about 20 minutes, which leaves about 20 for the notebook. The last five are the
closing slides.

Open `index.html` in a browser. There is no build step, no server and no network dependency:
the fonts, the Crusoe logos and the project logos are in `fonts/` and `img/`, and the QR codes
are in `qr/`.

## Driving it

| key | does |
|---|---|
| right arrow, space | next build, then next slide |
| left arrow | back |
| down, up | skip a whole slide |
| n | speaker notes along the bottom |
| f | fullscreen |
| home, end | first slide, last slide |
| ? | this list |

Clicking works too: the right side of the screen goes forward, the left edge goes back.
The URL carries the slide number, so `index.html#22` reloads where you were. After the
notebook, the right arrow walks the five closing slides.

## The index along the bottom

Every slide has its number in a row along the very bottom: 1 to 30.

- The yellow chip is the slide you are on. The thin line under it fills as you click through
  that slide's builds, so a full line means the next click changes slide.
- Lighter numbers are slides you have passed. Darker ones are still to come.
- There is a wider gap after each agenda slide, so the groups are the sections of the talk.
- Hover a number to see that slide's title. Click it to jump there.

The numbers are built by the script from the slides themselves, so adding, removing or
reordering slides needs no change to the index.

## The slides

| # | slide | form |
|---|---|---|
| 1 | Post-Training At Scale, with the second half of the talk title under it | static |
| 2 | Agenda | 1 click highlights the first topic |
| 3 | The LLM Training Pipeline | 9 builds: the stages with sample answers, then the three ways |
| 4 | Bridge: one line into supervised fine-tuning | static |
| 5 | How Supervised Fine-Tuning Works | 5 builds |
| 6 | Inference-Time Scaling | 5 builds |
| 7 | Agenda | 1 click ticks topic 1 |
| 8 | What Is Reinforcement Learning? | 6 builds, with a looping robot-in-a-maze example |
| 9 | Reinforcement Learning For A Language Model | 6 builds: arrives as the same loop with every block empty; each click fills in one language-model term and adds the matching piece to the example; the last click dims everything except the rollouts and names them in a pop-up |
| 10 | Breaker: the tries from slide 9 move to the middle, then one question | static, plays once on arrival |
| 11 | A Rollout, Token By Token | 9 builds: the first row one piece per click, each drawn token moves into the next state, then the verifier, the reward and a note on the verifier |
| 12 | Where The Reward Comes From | 5 builds: right or wrong (a verifier), a matter of taste (a reward model), the names RLVR and RLHF, then focus on RLVR |
| 13 | Agenda | 1 click ticks topic 2 |
| 14 | Breaker: one question, then the GRPO loss as a teaser | 1 build |
| 15 | GRPO: Group Relative Policy Optimization | 6 builds: four rollouts as rows of token blocks, one reward each, the average, the advantage, then the advantage sweeps over every token of its row |
| 16 | What One Token Adds To The Loss | 5 builds: a token from rollout 1 (pink) and one from rollout 2 (yellow), each with its probability before and after the update |
| 17 | The Loss, Decoded | 6 builds: the slide 14 equation, one term per click, against the slide 15 picture |
| 18 | Agenda | 1 click ticks topic 3 |
| 19 | Every RL Step Is Two Workloads | 4 builds: the step as a loop, then inference and training are named |
| 20 | Two Workloads, Two Stacks | 4 builds: inference engines, training engines, the glue between them, then build or use a managed service |
| 21 | Crusoe Cloud: The Full AI Stack | 6 builds: arrives as two empty frames. Then the AI cloud platform, open models, inference, LLMOps, post-training. The last click dims everything except Managed RL |
| 22 | GRPO On Crusoe Managed RL | 7 builds: arrives as two empty boxes, laptop on the left, Crusoe on the right. Then one training step, one API call per row. The last click dims everything except the datums box |
| 23 | Breaker: the datums box moves to the middle, then one question | static, plays once on arrival |
| 24 | One Prompt, Four Rollouts, Four Datums | 4 builds: the prompt as tokens, then four rollouts with their logprobs from the sampler, rewards and advantages from your code, one datum each. The last click dims everything except rollout 2 |
| 25 | A Datum Is One Rollout | 6 builds: rollout 2 on top, one tile per token as the Qwen tokenizer splits "24+48=" (every digit is its own token), then model_input, target_tokens, what the trainer makes of them, logprobs, advantages, and last the same four lists as a sample datum |
| 26 | The Training Loop, In Code | 6 builds: the notebook's loop, one group of lines lit per click with one sentence under it |
| 27 | Agenda | 1 click ticks topic 4 and lands on Demo |
| 28 | GitHub | static: QR code, the GitHub mark and the address |
| 29 | Crusoe Managed RL Preview | static: QR code and the address of the blog post |
| 30 | Stay Connected | static: QR code, the Discord mark and the address |
| 31 | These Slides | static: QR code and the address of this deck online |
| 32 | Thank You | static: mirrors the title slide, with the LinkedIn QR code, mark and address |

Slides 3 to 26 share one visual language. Each block has its own colour (grey start,
cyan pretraining, green post-training, orange inference-time scaling, yellow RL, violet
distillation), only the block being talked about glows, and the prompt is always a yellow
card. Slides 4, 10, 14 and 22 are breakers: one line that says what comes next. Slide 10 opens with
the three tries exactly where slide 9 left them, moves them to the middle, then shows its line.
The start offset of that move is measured from the layout and stored on the `.mv` element as
`--tx` and `--ty`, so it needs re-measuring if the tries block on slide 9 ever moves.

## The agenda

The agenda comes back between sections. It arrives with the section you just finished
highlighted. One click ticks that section and moves the highlight to the next one. The five
topics are written once, in the `AG` list near the top of the script, and every agenda
slide is stamped from it: `<section class="slide agenda" data-cur="3">` means topic 3 is
the one coming next.

## The colour scheme

The ground and the panels are the Crusoe Managed RL booth demo's: near black, with neutral
panels. Colour sits in header bands, tokens and tiles, and each colour keeps one meaning:

| colour | means |
|---|---|
| amber | your side: your code on your laptop, the environment, the verifier |
| slate | Crusoe Managed RL |
| blue | the model: the agent, its tokens, inference, the sampler |
| green | training: post-training on the pipeline slide, the trainer, updating the weights |
| yellow | the prompt, a reward of +1, a positive advantage, and the thing to look at right now |
| pink | a negative advantage |

Slides 8, 9 and 11 use blue for the agent and its tokens, amber for the environment and the
verifier, and yellow for the prompt and the reward. Slide 9 draws the same loop as slide 8
with every block empty, then fills it in for a language model: agent, action (the first
token of try 1), state and environment (the full answer), reward (the verifier), then tries
2 and 3. Its labels are the exact RL terms: the agent is the LLM, an action is the next
token, the state is the prompt plus the text generated so far, the environment is the
prompt, the generated text so far and the verifier, and the reward arrives once, after the
full answer. Slide 11 opens try 2 from slide 9: one row per token, each row showing the
state, the LLM, the probability of each next token and the token that was drawn. The
drawn token then moves into the next row's state. The last click dims the rows and shows a
note on the verifier: it is ordinary code, so it needs answers that are right or wrong. The
probabilities on slide 11 are illustrative, not measured. Slide 12 picks that note up: the
same row (prompt, answer, scorer, reward) twice, once with a two-line function as the
scorer and once with a reward model trained on people's choices. The reward of 0.8 on the
right is illustrative. Slide 14 shows the loss the notebook computes, undecoded, as the thing this section
explains. Slide 15 explains GRPO from its name, with no detour through PPO, and the word
being explained lights up in the title. It is deliberately abstract: a block is a token, a
row is a rollout, and the reward, the average and the advantage are one number per row. There
are four rollouts with rewards 0, 1, 0, 1, so the advantages are plus and minus 0.5 and sum to
zero. The symbols over the columns (x, i, y, r, A) are the ones in the slide 14 equation.

Slide 16 takes one pink and one yellow token, in rollout order, and shows the one thing training can change,
the probability the model gives that token now, moving in the direction that lowers the
loss. Slide 17 brings the slide 14 equation back and lights one term per click while the
matching part of the slide 15 picture is ringed. The probabilities on slide 16 are illustrative.

Slide 19 redraws the GRPO step as a loop with the same blocks and names its two halves:
writing the rollouts is inference, updating the weights is training. Slide 20 shows the
open-source engines each half is built on, with their logos, and what has to sit between
them. Every engine on it is one that published RL post-training frameworks run on. The
slide does not say which framework uses which engine. The logo files are in `img/logos/`, unmodified, from each project's
own repository or brand assets.

Slide 21 is one training step as a block diagram, read top to bottom like the notebook's
loop. It arrives with both lanes empty: your code on your laptop on the left, Crusoe Managed
RL on the right with only its GPUs, and the words "Tinker-compatible API" between them. Each
click then adds one row. The right lane gets a Sampler, a Trainer with a loss curve that
redraws, and the saved adapter. Every row between the lanes is one API call, written exactly
as the notebook writes it, on one line, all the same width:

| call | what crosses |
|---|---|
| `sampler.sample()` | prompt tokens go over, tokens and logprobs come back |
| `training_client.forward_backward()` | datums go over, with the name of the loss |
| `training_client.optim_step()` | optimizer settings go over |
| `training_client.save_weights_and_get_sampling_client()` | a sampler handle comes back, not weights |

All four calls are drawn in one colour, the accent. The only other colour on the wire is the
dashed blue pill for what `sample()` returns. The loss and the optimizer step both run on the
Crusoe side: the client only sends the datums, the loss name and the Adam settings, which is
why the laptop column has nothing in the `optim_step` row.

The row with no arrow is scoring, which never leaves the laptop. It shows the rewards as plain
numbers, one per rollout: 0, +1, 0, +1, the same four as slide 15. The arrow of the step being
explained is drawn with moving dashes. There is no closing line on this slide. The last click
dims everything except the datums box, which glows. Nothing on the slide says "next slide". Slide 22 then opens with that same box,
still lit, exactly where slide 21 left it, moves it to the middle and asks what is inside one.
The move reuses the `.mv` mechanism from slide 10, so its `--tx` and `--ty` need re-measuring
if the datums box on slide 21 ever moves.

Slide 23 answers the question with the rollout the deck has followed since slide 9: the
prompt, then the tokens 7, 2 and `<EOS>`, the end-of-sequence token that slide 11 calls stop.
A datum is four rows of the same length, one fewer than the rollout has tokens. The clicks go
in the order you would say it: model_input, target_tokens, then the symbol for what the
trainer computes from those two, then logprobs to compare it with, then advantages.

| row | holds | in the loss |
|---|---|---|
| `model_input` | every token except the last | with the next row, what the trainer computes the new probability from |
| `target_tokens` | every token except the first, so each target sits under the token before it | |
| `logprobs` | the sampler's log-probability of each answer token, zero over the prompt | the old probability |
| `advantages` | the rollout's advantage divided by N on each answer token, zero over the prompt | the advantage and the 1/N |

The tiles of a row arrive one after another, and the target row slides one place to the left
after it lands. The symbols on the right sit on a short line that is centred on their letters.
The last click swaps the picture for a card titled A Sample Datum: the same four lists written
as data, `model_input` on its own and the other three inside `loss_fn_inputs`, with the same
coloured tokens. It is a picture of the structure, not literal JSON: the words stand for
integer token ids, which the card says, and in the SDK each list sits in a small typed wrapper
(`ModelInput`, `TensorData`). The logprobs are the logs of the probabilities on slide 11
(0.62, 0.71, 0.93). The four prompt tokens are illustrative: a real prompt goes through the
chat template and is much longer.

Slide 24 is the notebook's loop cell with its comments, logging and evaluation left out. The
statements are the notebook's own, so check it against the notebook if the loop cell changes.
Each click lights one group of lines, in the order of the rows on slide 21, and shows one
sentence under the code. The word `datums` is lit wherever it appears. The tags on the right
say where each line runs, laptop on the left and Crusoe on the right, the same sides as the
diagram.

Order to the end: the diagram (21), the datum (22, 23), the code (24), the agenda tick into
the demo (25), the notebook, then the five closing slides (26 to 30).

The equations are MathML, so they are laid out by the browser in a maths typeface from the
machine (STIX on a Mac). Check slides 14 to 17 once on the machine you present from.

## The closing slides

Five slides: GitHub, the Crusoe Managed RL preview, Discord, these slides, then Thank You with
LinkedIn. Each shows one QR code and, under it, the address in text with the brand mark in
front. The first part of the address is grey and the part worth reading is yellow.

| slide | QR image | address shown | the QR code opens |
|---|---|---|---|
| 26 GitHub | `qr/github.png` | github.com/crusoecloud/crusoe-developer-hub | `https://github.com/crusoecloud/crusoe-developer-hub` |
| 27 Preview | `qr/preview.png` | crusoe.ai/resources/blog/managed-rl-9b-model-beats-1t-finqa | `https://www.crusoe.ai/resources/blog/managed-rl-9b-model-beats-1t-finqa` |
| 28 Discord | `qr/discord.png` | discord.gg/tRKs5bMyry | `https://discord.gg/tRKs5bMyry` |
| 29 These Slides | `qr/slides.png` | debnsuma.github.io/my-blog/presentations/post-training-at-scale | `https://debnsuma.github.io/my-blog/presentations/post-training-at-scale/` |
| 30 LinkedIn | `qr/linkedin.png` | linkedin.com/in/suman-d | `https://www.linkedin.com/in/suman-d/` |

The addresses live in the `LINKS` list near the end of the script in `index.html`. Each entry
is two strings: the grey part, then the yellow part. A missing image shows a dashed placeholder,
and an empty entry leaves its line blank, so nothing is ever shown that is not real. Use dark
modules on a light background, or the code will not scan off a dark slide.

The five images were made with `segno` and read back with a QR decoder to confirm the
address. The GitHub, Discord and LinkedIn marks are the single-path versions from Simple Icons
11.15.0 (CC0), drawn in white, which each of the three brands allows on a dark background. The
mark on the preview slide is the Crusoe burst.

## Editing

One file. Each slide is a `<section class="slide">`.

- `data-step="n"` shows an element from build n onwards
- `data-only="2-3"` shows an element only during those builds
- `data-hl="3"` lights one element and dims its neighbours during that build
- `data-dim="8"` dims an element from build 8 onwards
- `data-cur="2-4"` adds the class `cur` during those builds, which is what makes a block glow
- speaker notes live in the `<div class="nsrc">` at the end of each section

To check one state without clicking through, `index.html?k=99#17` opens slide 17 on its
last build.

## Sources

Slide 3 follows figure 1.5 of *Build a Reasoning Model (From Scratch)*, and slide 6 its
chapters 4 and 5. Slide 15 follows the GRPO paper (DeepSeekMath) for the method and this
notebook for the advantage, which is the reward minus the group mean. Slide 21 follows the layout of the booth demo's "How To Train" tab, rebuilt for this
notebook's example. Slides 23 and 24 follow the notebook's `build_datums` function and loop cell.
