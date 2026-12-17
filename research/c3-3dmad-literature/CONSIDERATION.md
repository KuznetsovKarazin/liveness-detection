# Personal consideration

Among the works I read in full, none compares RGB, measured depth and fusion on 3DMAD under one protocol: those with
grey level and depth have no fusion (W1, W2), those with fusion do not report depth alone (W3, W8). The first
possible contribution is therefore the complete comparison of the three modalities under one protocol, unless W5–W7,
which claim fusion in their abstracts and whose full texts I have not read, already provide it.

The second is repeatability: none of the works read in full publishes its fold lists (only W2's can be derived,
(b)), and none of them reports anti-spoofing results on the official split ((h); (a)), while our protocol
(`research/c3-3dmad-protocol/`, pull request #49, not merged) has a fixed fold rule, a generator of the fold table
and checks, so far tested only on invented data. Our folds are not the authors' (W2), and this must be said.

The third takes up the question of how much a depth-based result depends on facial geometry and how much on the
sensor, which also applies to 3DMAD: one work separates masks from faces using only the temporal variation of depth,
on three test subjects, and its authors themselves name material and reflectivity as the most likely cause (W4,
(d)). I would propose control comparisons that separate shape from noise, for example time-averaged depth against a
single frame. This is a proposal, not a result.

With colour or grey level the errors are already near zero (W1, W2, (f)): I do not expect a better number, but to
understand where depth adds something.
