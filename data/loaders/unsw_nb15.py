"""
UNSW-NB15 (the partitioned training-set / testing-set CSVs that include a header row).
Only BENIGN, DOS and PROBE can be derived; the dataset has no brute-force or web-attack category.
VERIFIED ONLY against fixtures that reproduce the documented format - not against the real files.
"""
from data.loaders.base import DatasetSpec
from data.schema import FeatureSchema

NUMERIC = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl", "sload", "dload",
    "sloss", "dloss", "sinpkt", "dinpkt", "sjit", "djit", "swin", "dwin", "tcprtt", "synack",
    "ackdat", "smean", "dmean", "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
]
CATEGORICAL = {
    "proto": ["tcp", "udp", "icmp", "arp", "ospf", "sctp"],
    "service": ["-", "http", "dns", "ftp", "ftp-data", "smtp", "ssh", "pop3", "ssl", "irc", "snmp", "radius", "dhcp"],
    "state": ["fin", "con", "int", "req", "rst", "eco", "clo", "acc", "par", "urn", "no"],
}
LABEL_MAP = {
    "normal": "BENIGN",
    "dos": "DOS",
    "reconnaissance": "PROBE",
    # NOT mapped (excluded, reported): fuzzers, analysis, backdoor, exploits, generic, shellcode, worms
}

SPEC = DatasetSpec(
    key="unsw_nb15", display_name="UNSW-NB15", label_column="attack_cat",
    schema=FeatureSchema("unsw_nb15", NUMERIC, CATEGORICAL, log_transform=True), label_map=LABEL_MAP,
    obtain_hint=("Download UNSW_NB15_training-set.csv / UNSW_NB15_testing-set.csv yourself from the UNSW Canberra "
                 "Cyber dataset page and point dataset.paths at the file(s) or folder."),
    notes="Only BENIGN/DOS/PROBE are available; Analysis, Fuzzers, Exploits, Generic, Backdoor, Shellcode, Worms are excluded.",
)


def load(paths, **kw):
    from data.loaders.base import load_benchmark
    return load_benchmark(SPEC, paths, **kw)
