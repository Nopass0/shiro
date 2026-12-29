"""Проверка предельно достижимого совпадения на прежних и новых станциях."""

import argparse
import json
from pathlib import Path

from bench.office_pair_near import run

STATIONS = {
    "Miami": ["USW00012839", "USW00012882"],
    "Houston": ["USW00012960", "USW00012918"],
    "Austin": ["USW00013904", "USW00013958"],
    "Portland": ["USW00024229", "USW00024242"],
    "Dallas": ["USW00013960", "USW00003971"],
    "Las Vegas": ["USW00053123", "USW00053127"],
    "Washington": ["USW00013743", "USW00093738"],
    "Los Angeles": ["USW00023174", "USW00093134"],
}
HASH = {
    "USW00012839": "3c97b53acda70cf99722b520b4f9dccaf6185e0a3309aebaed28d90756c7dba3",
    "USW00012882": "5b7c8d3a4c6bbbf392d2eef75339ef5925790bcb1df25e2e866d94791d2e83a0",
    "USW00012960": "e703a9bd60e86d20539345b11d0355c4011ba4c0a12dd150b42969c3f9f1de00",
    "USW00012918": "0a4bddb43cd33a462dde406ab63a1ef03fcd962fc5b539adc0334ed8c98d45c9",
    "USW00013904": "f165693890c7ae88327285303b027661e80c630cd7e24972d0c750caa91af3d3",
    "USW00013958": "89af0a04b325e55109c97726a4a453ec12fada6f06151199794b52116ae3d8e3",
    "USW00024229": "5c3b02fbc57bc16384e228455f3802e623b348fb7b50b03d382392a3cac15b1a",
    "USW00024242": "82540d24072399d1cabeb05a4af30c6148bf79ea3fa71cf7d8dd077458f4b740",
    "USW00013960": "2baf55eded93b5b383741fd4e973bf46f8ad9c5a788b686d6039cbbb93f25ecc",
    "USW00003971": "71c84af195561bbf26001605039caf1aa280939eb9542f3422172e693bfcd8ac",
    "USW00053123": "fc64a6b4bd7fa513e11672f800aad16f170f92c6aa91a5c9555edc6875ded85e",
    "USW00053127": "84863331efe95d09621ac816c38125b92bfd81bcd5a4feafd944a1cc4fb2a632",
    "USW00013743": "9df978055d8ec9deb53b26988fb1632f297958baa09fa08105bdcd4c5dbd8993",
    "USW00093738": "af1d98b722e7413aa8f997c580c7c3b3f7762288e41a5ab836929fb6f75e6878",
    "USW00023174": "646f04512df4ac27be25295833c7ebf830eec0395f1f4243d8684bf81b2b84e3",
    "USW00093134": "81947bd6ae40ce6bb21a2ba952814c968b901704694b221b90e414014d1166f0",
}

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("fresh", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    past = run(args.previous, ceiling=True)
    print("previous", past["totals"], flush=True)
    fresh = run(
        args.fresh, start=2022, hashes=HASH, groups_by_name=STATIONS, ceiling=True
    )
    print("fresh", fresh["totals"], flush=True)
    with args.out.open("x", encoding="utf8") as f:
        print(
            json.dumps(
                {"previous": past, "fresh": fresh}, indent=2, ensure_ascii=False
            ),
            file=f,
        )
