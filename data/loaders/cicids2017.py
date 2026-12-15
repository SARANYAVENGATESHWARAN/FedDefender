"""
CICIDS2017 (CIC-IDS-2017, "MachineLearningCVE" per-day CSVs).
Column names follow the public CICFlowMeter documentation (leading spaces are stripped).
VERIFIED ONLY against fixtures that reproduce the documented format - not against the real files.
"""
from data.loaders.base import DatasetSpec
from data.schema import FeatureSchema

NUMERIC = [
    "destination_port", "flow_duration", "total_fwd_packets", "total_backward_packets",
    "total_length_of_fwd_packets", "total_length_of_bwd_packets", "fwd_packet_length_mean",
    "bwd_packet_length_mean", "flow_bytes_s", "flow_packets_s", "flow_iat_mean", "flow_iat_std",
    "fwd_iat_mean", "bwd_iat_mean", "fin_flag_count", "syn_flag_count", "rst_flag_count",
    "psh_flag_count", "ack_flag_count", "packet_length_mean", "packet_length_std",
    "average_packet_size", "init_win_bytes_forward", "init_win_bytes_backward", "down_up_ratio",
]

# keys are normalised labels (see data.dataset_mapper.normalize_label)
LABEL_MAP = {
    "benign": "BENIGN",
    "dos hulk": "DOS", "dos goldeneye": "DOS", "dos slowloris": "DOS", "dos slowhttptest": "DOS",
    "ddos": "DOS",                       # distributed DoS: same family, mapped to DOS
    "portscan": "PROBE",
    "ftp patator": "BRUTE_FORCE", "ssh patator": "BRUTE_FORCE",
    "web attack brute force": "WEB_ATTACK", "web attack xss": "WEB_ATTACK",
    "web attack sql injection": "WEB_ATTACK",
    # NOT mapped (excluded, reported): bot, infiltration, heartbleed
}

SPEC = DatasetSpec(
    key="cicids2017", display_name="CICIDS2017", label_column="label",
    schema=FeatureSchema("cicids2017", NUMERIC, log_transform=True), label_map=LABEL_MAP,
    obtain_hint=("Download the CICIDS2017 'MachineLearningCVE' CSV files yourself from the Canadian Institute "
                 "for Cybersecurity (UNB) dataset page and point dataset.paths at the file(s) or folder."),
    notes="Bot, Infiltration and Heartbleed rows are excluded (no defensible mapping to the 5 categories).",
)


def load(paths, **kw):
    from data.loaders.base import load_benchmark
    return load_benchmark(SPEC, paths, **kw)
