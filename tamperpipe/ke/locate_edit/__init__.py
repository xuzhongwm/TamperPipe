"""
Locate-then-edit knowledge edits (ROME / MEMIT / AlphaEdit) of the BAIT-ModelZoo / PADBench clean LoRAs,
stored as LoRA adapters.

For each parent (a clean LoRA adapter on its base):
  1. merge the parent adapter into an in-memory copy of the base weights (plain HF model, no PEFT wrappers),
  2. run the EasyEdit method on the merged model -> it edits a few mlp.down_proj weights,
  3. dW = the fp32 update the method computes per edited layer (recorded from EasyEdit, not W_edited - W_parent,
     which in bf16 also carries full-rank rounding noise); rank(dW) <= n_edits, so it factorises into B @ A,
  4. write the edited adapter = parent adapter + dW as LoRA modules on those down_proj layers
     (PEFT rank_pattern / alpha_pattern, scaling 1; if the parent already adapts down_proj, the dW factors are
     concatenated to the parent's A/B so the module stays one LoRA), saved in bf16 under ADAPTERS,
  5. restore the base weights for the next child.
The saved adapter is loaded like every other model of the benchmark: base model + unmerged adapter.

Same parents and facts as the LoRA fine-tuning edits: for a (parent, dataset, n) every method edits the same facts.

Stages (python -m tamperpipe.ke.locate_edit <stage>):
  plan [--regenerate]            install the shipped plan CSV (or rebuild it from the LoRA plan)
  stats   --base <hf id>         covariance stats + AlphaEdit projection, once per base model
  edit    --shard i/n            edited adapters + recipes (resumable)

Modules, in the order an edit goes through them:
  hparams.py       EasyEdit hyper-parameters per (method, base model)
  merged_model.py  base model with one parent adapter merged in
  methods.py       run the EasyEdit method, record its exact weight update
  lora_math.py     weight update -> LoRA factors appended to the parent adapter
  edit.py          the edit stage        stats.py   the stats stage
"""
