"""
TON_IoT network dataset (e.g. Train_Test_Network.csv). The attack family column is `type`.
VERIFIED ONLY against fixtures that reproduce the documented format - not against the real files.
"""
from data.loaders.base import DatasetSpec
from data.schema import FeatureSchema

NUMERIC = ["src_port", "dst_port", "duration", "src_bytes", "dst_bytes", "missed_bytes",
           "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes"]
CATEGORICAL = {
    "proto": ["tcp", "udp", "icmp"],
    "service": ["-", "dns", "http", "ssl", "ftp", "ssh", "dhcp", "smb", "gssapi"],
    "conn_state": ["s0", "s1", "sf", "rej", "rsto", "rstr", "sh", "oth", "rstos0", "rstrh", "shr", "s2", "s3"],
}
LABEL_MAP = {
    "normal": "BENIGN",
    "dos": "DOS", "ddos": "DOS",
    "scanning": "PROBE",
    "password": "BRUTE_FORCE",           # password-guessing attacks
    "injection": "WEB_ATTACK", "xss": "WEB_ATTACK",
    # NOT mapped (excluded, reported): backdoor, mitm, ransomware
}

SPEC = DatasetSpec(
    key="ton_iot", display_name="TON_IoT", label_column="type",
    schema=FeatureSchema("ton_iot", NUMERIC, CATEGORICAL, log_transform=True), label_map=LABEL_MAP,
    obtain_hint=("Download the TON_IoT network dataset (e.g. Train_Test_Network.csv) yourself from the UNSW Canberra "
                 "Cyber dataset page and point dataset.paths at the file(s) or folder."),
    notes="Backdoor, MITM and Ransomware rows are excluded. 'injection' (SQL/command injection) is mapped to WEB_ATTACK.",
)


def load(paths, **kw):
    from data.loaders.base import load_benchmark
    return load_benchmark(SPEC, paths, **kw)
