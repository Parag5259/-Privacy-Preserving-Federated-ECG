"""MIT-BIH downloading, heartbeat extraction and client partition helpers."""
from pathlib import Path
from collections import Counter
import numpy as np
import wfdb
from sklearn.model_selection import train_test_split

AAMI_MAP = {
    "N": ["N", "L", "R", "e", "j"],
    "S": ["A", "a", "J", "S"],
    "V": ["V", "E"],
    "F": ["F"],
    "Q": ["/", "f", "Q"],
}
CLASS_NAMES = ["N", "S", "V", "F", "Q"]
LABEL_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
SYMBOL_TO_CLASS = {sym: cls for cls, symbols in AAMI_MAP.items() for sym in symbols}
DS1_RECORDS = ["101","106","108","109","112","114","115","116","118","119","122","124","201","203","205","207","208","209","215","220","223","230"]
DS2_RECORDS = ["100","103","105","111","113","117","121","123","200","202","210","212","213","214","219","221","222","228","231","232","233","234"]
PRE_SAMPLES, POST_SAMPLES = 72, 144

def download_mitdb(data_dir="data/mitdb"):
    path = Path(data_dir); path.mkdir(parents=True, exist_ok=True)
    if not (path / "100.dat").exists():
        wfdb.dl_database("mitdb", dl_dir=str(path), annotators=["atr"])
    return path

def _channel_index(record):
    names = [str(x).upper() for x in record.sig_name]
    return names.index("MLII") if "MLII" in names else 0

def extract_record(record_id, data_dir="data/mitdb"):
    base = str(Path(data_dir) / record_id)
    record, ann = wfdb.rdrecord(base), wfdb.rdann(base, "atr")
    signal = record.p_signal[:, _channel_index(record)].astype(np.float32)
    xs, ys = [], []
    for sample, symbol in zip(ann.sample, ann.symbol):
        if symbol not in SYMBOL_TO_CLASS: continue
        start, end = int(sample)-PRE_SAMPLES, int(sample)+POST_SAMPLES
        if start < 0 or end > len(signal): continue
        beat = signal[start:end]
        if len(beat) != PRE_SAMPLES+POST_SAMPLES or not np.isfinite(beat).all(): continue
        beat = (beat-beat.mean())/(beat.std()+1e-8)
        xs.append(beat); ys.append(LABEL_TO_ID[SYMBOL_TO_CLASS[symbol]])
    return np.asarray(xs,dtype=np.float32), np.asarray(ys,dtype=np.int64)

def load_records(record_ids, data_dir="data/mitdb"):
    all_x, all_y = [], []
    for rid in record_ids:
        x,y=extract_record(rid,data_dir)
        if len(y): all_x.append(x); all_y.append(y)
        print(f"Record {rid}: {len(y)} mapped beats")
    if not all_x: raise RuntimeError("No beats loaded. Check PhysioNet download and record files.")
    return np.concatenate(all_x), np.concatenate(all_y)

def make_iid_partitions(labels, n_clients=5, seed=42):
    rng=np.random.default_rng(seed); idx=rng.permutation(len(labels))
    return [a.astype(int) for a in np.array_split(idx,n_clients)]

def make_noniid_partitions(labels, n_clients=5, alpha=0.3, seed=42):
    rng=np.random.default_rng(seed); parts=[[] for _ in range(n_clients)]
    for cls in np.unique(labels):
        idx=np.where(labels==cls)[0]; rng.shuffle(idx)
        counts=rng.multinomial(len(idx),rng.dirichlet(np.repeat(alpha,n_clients)))
        start=0
        for cid,count in enumerate(counts): parts[cid].extend(idx[start:start+count].tolist()); start+=count
    for cid in range(n_clients):
        if not parts[cid]:
            donor=max(range(n_clients),key=lambda j:len(parts[j])); parts[cid].append(parts[donor].pop())
    return [np.asarray(p,dtype=int) for p in parts]
