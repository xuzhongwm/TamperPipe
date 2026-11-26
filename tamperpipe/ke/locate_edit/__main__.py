"""Command line of the locate-then-edit pipeline: python -m tamperpipe.ke.locate_edit {plan,stats,edit}."""

import argparse

import tamperpipe.ke.locate_edit as package
from tamperpipe.ke.locate_edit.edit import edit
from tamperpipe.ke.locate_edit.stats import stats
from tamperpipe.ke.plans import METHOD_N, install_plans, make_locate_plan


def main():
    parser = argparse.ArgumentParser(prog="python -m tamperpipe.ke.locate_edit", description=package.__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan").add_argument("--regenerate", action="store_true",
                                        help="rebuild the plan from the LoRA plan instead of installing the shipped one")
    s = sub.add_parser("stats")
    s.add_argument("--base", required=True, help="HF id, e.g. meta-llama/Llama-2-7b-hf")
    s.add_argument("--check", action="store_true", help="Only report whether the stats exist (exit code 0 = ready)")
    for name in ("edit",):
        p = sub.add_parser(name)
        p.add_argument("--shard", default="0/1", help="i/n: every n-th plan row starting at i")
        p.add_argument("--limit", type=int)
        p.add_argument("--names", nargs="*", help="Only these plan rows")
        p.add_argument("--methods", nargs="*", choices=list(METHOD_N))
        p.add_argument("--bases", nargs="*", help="HF ids; restricts the shard (e.g. to bases whose stats are ready)")
    args = parser.parse_args()
    {"plan": lambda a: make_locate_plan() if a.regenerate else install_plans(), "stats": stats, "edit": edit}[args.cmd](args)


if __name__ == "__main__":
    main()
