"""Save a stage-by-stage trace for the two dynamic policy review examples."""
import argparse
from pathlib import Path
import json
from unittest.mock import patch
from pm25_replay6 import paired_regimes, evaluate_arm, panel


def run(prior, extra, historical, dest):
    out = {}
    evaluate = paired_regimes.evaluate
    for year,frames,_ in panel(prior,extra,historical):
        if year not in (2024,2022):
            continue
        index = {2024:10,2022:11}[year]
        frame = frames[index-1]
        def capture(*args,**kwargs):
            report,product = evaluate(*args,**kwargs)
            gate = report.get("delivery_review",{})
            out[str(year)] = dict(aqs=f"{frame.attrs['sites'][0][0]:09d}",
                verdict=report["verdict"],approved=bool(product),
                trial=bool(report.get("trial_artifact")),active=report["active_candidates_on_confirmation"],
                classification=report["initial_partition"], tree=report["frozen_tree"],
                confirmation=report["three_way_confirmation"],
                review=gate)
            return report,product
        with patch.object(paired_regimes,"evaluate",capture):
            evaluate_arm([frame],"auto","combined")
        if len(out)==2:
            break
    dest.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False,
                               default=lambda x:x.item())+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("prior","extra","historical","dest"):
        cli.add_argument(name,type=Path)
    run(**vars(cli.parse_args()))