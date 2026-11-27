"""The 17 evaluation languages and their Joshi et al. (2020) resource tiers."""

TIER = {"eng": 5, "swa": 2, "hau": 2, "yor": 2, "amh": 2, "zul": 2, "xho": 2,
        "ibo": 1, "sna": 1, "kin": 1, "sot": 1, "lug": 1, "lin": 1, "wol": 2,
        "orm": 1, "twi": 1, "ewe": 1}
LANGS = list(TIER)
AFRICAN = [lang for lang in TIER if lang != "eng"]
