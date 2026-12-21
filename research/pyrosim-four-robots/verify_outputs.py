"""Compare archived Pyrosim replays with Experiment 004. Read-only, standard library.

python verify_outputs.py
python verify_outputs.py --reference reference --results results --json

All paths are results directories. Missing or malformed cases give exit code 2.
Valid differences are findings. Add --strict to give those exit code 1.
"""

import argparse
import gzip
from hashlib import sha256
import json
from math import asin, ceil, dist, isfinite
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SEEDS = (101, 211, 307, 419, 523)
LIMITS = {"burrower": 9, "acrobat": 8, "scavenger": 11, "amphibian": 8}
OUTCOMES = {"burrower": "tail_x_m", "acrobat": "gaps_cleared",
            "scavenger": "delivered", "amphibian": "distance_m"}
DIM = {"sphere": 1, "cylinder": 2, "box": 3}
FPS = 24
EPS = 1e-8


def check(ok, message):
    if not ok:
        raise ValueError(message)


def finite(x):
    return type(x) in (int, float) and isfinite(x)


def parse_float(token):
    x = float(token)
    check(isfinite(x), f"nonfinite JSON value {token}")
    return x


def unique(items):
    obj = dict(items)
    check(len(obj) == len(items), "duplicate JSON key")
    return obj


def load(path, manifest=None):
    blob = path.read_bytes()
    if manifest and path.name in manifest:
        check(sha256(blob).hexdigest() == manifest[path.name], f"checksum failure for {path.name}")
    if path.suffix == ".gz":
        blob = gzip.decompress(blob)
    return json.loads(blob, parse_constant=parse_float, parse_float=parse_float,
                      object_pairs_hook=unique)


def manifest(folder):
    f = folder / "SHA256SUMS"
    if not f.is_file():
        return {}
    pairs = [line.split(maxsplit=1) for line in f.read_text().splitlines() if line.strip()]
    return {name.removeprefix("*").removeprefix("./"): digest for digest, name in pairs}


def vector(v, length):
    return isinstance(v, list) and len(v) == length and all(map(finite, v))


def validate_scene(scene, task):
    frames, focus, duration = scene["frames"], scene["focus"], scene["duration"]
    check(finite(duration) and 0 <= duration <= LIMITS[task] + EPS, "invalid duration")
    check(isinstance(frames, list) and isinstance(focus, list) and
          len(frames) == len(focus) == 1 + ceil(FPS*duration - EPS), "invalid frame count or focus count")
    check(all(vector(point, 3) for point in focus), "invalid camera focus")
    n = len(frames[0])
    for i, frame in enumerate(frames):
        check(isinstance(frame, list) and len(frame) == n > 0, f"invalid shape count at frame {i}")
        for j, part in enumerate(frame):
            if not isinstance(part, list) or len(part) != 5:
                raise ValueError(f"malformed shape at frame {i}, index {j}")
            kind, xyz, q, size, role = part
            if not (kind in DIM and vector(xyz, 3) and vector(q, 4)
                    and abs(sum(x*x for x in q) - 1) <= 1e-6 and vector(size, DIM[kind])
                    and min(size) > 0 and isinstance(role, str) and role):
                raise ValueError(f"invalid geometry at frame {i}, index {j}")
    last = 0.
    check(isinstance(scene["events"], list), "invalid events")
    for event in scene["events"]:
        time, _, _ = event_fields(task, event)
        check(finite(time) and last <= time <= duration + EPS, "invalid event time or order")
        last = time


def event_fields(task, event):
    key, action, index = {
        "burrower": ("time", "label", None), "acrobat": ("time_s", "event", "gap"),
        "scavenger": ("time", "action", "disc"), "amphibian": ("time", "label", None)
    }[task]
    check(isinstance(event[action], str) and event[action], "invalid event name")
    if index:
        check(type(event[index]) is int and 1 <= event[index] <= (3 if index == "gap" else 4),
              "invalid event object")
    return event[key], event[action], event[index] if index else None


def validate_result(item, task):
    check(finite(item["score"]), "invalid score")
    m = item["metrics"]
    check(isinstance(m["success"], bool), "success must be boolean")
    check(all(finite(v) for k, v in m.items() if k != "success"), "invalid metric")
    if task == "burrower":
        passed = m["tail_x_m"] >= 2.44
    elif task == "acrobat":
        check(type(m["gaps_cleared"]) is int and 0 <= m["gaps_cleared"] <= 3, "invalid gap count")
        passed = m["gaps_cleared"] == 3
    elif task == "scavenger":
        check(type(m["delivered"]) is int and type(m["picked_up"]) is int and
              0 <= m["delivered"] <= m["picked_up"] <= 4, "invalid payload counts")
        passed = m["delivered"] == 4
    else:
        passed = m["finish_s"] >= 0
    check(m["success"] == passed, "success conflicts with outcome")
    validate_scene(item["scene"], task)


def orientation_gap(q, r):
    # Unit quaternions q and -q describe one orientation. Use a chord for tiny angles.
    if q == r:
        return 0.
    chord = min(dist(q, r), dist(q, [-v for v in r]))
    return 4*asin(min(1., chord/2))


def compare_scenes(left, right, task):
    events_a = [event_fields(task, e) for e in left["events"]]
    events_b = [event_fields(task, e) for e in right["events"]]
    same_events = len(events_a) == len(events_b) and all(
        a[1:] == b[1:] and abs(a[0]-b[0]) <= EPS for a, b in zip(events_a, events_b))
    la, lb = len(left["frames"]), len(right["frames"])
    dt = abs(right["duration"] - left["duration"])
    first = None
    max_pos = max_angle = max_size = max_focus = 0.
    role_changes = mismatched = compared = 0
    for i, (a, b) in enumerate(zip(left["frames"], right["frames"])):
        # A terminal frame can be between regular samples. Never pair different times.
        ta, tb = min(i/FPS, left["duration"]), min(i/FPS, right["duration"])
        if abs(ta-tb) > EPS:
            break
        check(len(a) == len(b), f"shape count differs at frame {i}")
        compared += 1
        changed = False
        max_focus = max(max_focus, dist(left["focus"][i], right["focus"][i]))
        for j, (x, y) in enumerate(zip(a, b)):
            check(x[0] == y[0], f"shape type differs at frame {i}, index {j}")
            role_changes += x[4] != y[4]
            if x[1:4] == y[1:4]:
                continue
            p, angle = dist(x[1], y[1]), orientation_gap(x[2], y[2])
            size = max(abs(u-v) for u, v in zip(x[3], y[3]))
            max_pos, max_angle, max_size = max(max_pos, p), max(max_angle, angle), max(max_size, size)
            if max(p, angle, size) > EPS:
                changed = True
                if first is None:
                    first = {"frame": i, "time_s": ta, "part": j, "role": x[4]}
        mismatched += changed
    return {
        "frames": [la, lb], "aligned_frames": compared, "divergent_aligned_frames": mismatched,
        "first_pose_difference": first, "duration_abs_s": dt, "max_position_m": max_pos,
        "max_rotation_rad": max_angle, "max_size_m": max_size, "max_focus_m": max_focus,
        "role_changes": role_changes, "same_events": same_events,
        "same_pose": mismatched == 0 and compared == la == lb and dt <= EPS,
    }


def compare_case(task, seed, featured, section, index, left, right, champion):
    case = 0 if section == "shots" else index+1
    for source, obj in (("004", left), ("replay", right)):
        try:
            check(type(obj.get("case", case)) is int and obj.get("case", case) == case,
                  "case number mismatch")
            validate_result(obj, task)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"{source} {exc}") from exc
    row = left["row"] if not case else champion
    if not case or "row" in right:
        for label in ("birth", "id"):
            check(type(right["row"][label]) is int and row[label] == right["row"][label],
                  f"lineage {label} mismatch")
        for label in ("metrics", "score"):
            if label in right["row"]:
                check(right["row"][label] == right[label], f"inconsistent row {label}")
        if "traits" in right["row"]:
            check(right["row"]["traits"] == row["traits"], "different design traits")
    a, b = left["metrics"], right["metrics"]
    check(a.keys() == b.keys(), "metric names differ")
    diffs = {k: abs(b[k]-a[k]) for k in a if k != "success"}
    check(all(map(isfinite, diffs.values())), "nonfinite metric differences")
    ds = abs(right["score"]-left["score"])
    check(isfinite(ds), "nonfinite score difference")
    outcome = OUTCOMES[task]
    same_success = a["success"] == b["success"]
    scene = compare_scenes(left["scene"], right["scene"], task)
    same_metrics = same_success and max(diffs.values()) <= EPS
    same_scene = (scene["same_pose"] and scene["same_events"] and not scene["role_changes"]
                  and scene["max_focus_m"] <= EPS)
    return {
        "task": task, "seed": seed, "featured": seed == featured, "case": case,
        "sample": f"test{case}" if case else f"shot{index+1}", "birth": row["birth"], "id": row["id"],
        "score": [left["score"], right["score"]], "score_abs": ds,
        "success": [a["success"], b["success"]], outcome: [a[outcome], b[outcome]],
        "metric_abs": diffs, "changed_metrics": {k: [a[k], b[k]] for k in diffs if diffs[k] > EPS},
        "same_success": same_success, "same_score": ds <= EPS, "same_metrics": same_metrics,
        "same_scene": same_scene, "same_all": ds <= EPS and same_metrics and same_scene, **scene,
    }


def summarize(rows):
    result = {"compared": len(rows), "successes": [sum(r["success"][j] for r in rows) for j in (0, 1)],
              "lost_success": sum(r["success"] == [True, False] for r in rows),
              "gained_success": sum(r["success"] == [False, True] for r in rows)}
    for key in ("same_success", "same_score", "same_metrics", "same_pose", "same_events", "same_scene", "same_all"):
        result[key] = sum(r[key] for r in rows)
    result["position_over_1mm"] = sum(r["max_position_m"] > .001 for r in rows)
    for key in ("aligned_frames", "divergent_aligned_frames"):
        result[key] = sum(r[key] for r in rows)
    for key in ("score_abs", "duration_abs_s", "max_position_m", "max_rotation_rad", "max_size_m", "max_focus_m"):
        result[key if key.startswith("max_") else "max_"+key] = max((r[key] for r in rows), default=None)
    result["max_metric_abs"] = {k: max(r["metric_abs"][k] for r in rows if k in r["metric_abs"])
                                for k in sorted({k for r in rows for k in r["metric_abs"]})}
    return result


def model_counts(folder, summary, hashes):
    """Check an available build archive without loading any assets into an engine."""
    path = folder / "models.zip"
    if not path.exists():
        return None
    if path.name in hashes:
        check(sha256(path.read_bytes()).hexdigest() == hashes[path.name], "models.zip checksum failure")
    counts = {"urdf": 0, "sdf": 0}
    with ZipFile(path) as archive:
        names = archive.namelist()
        check(sorted(names) == sorted(summary["assets"]), "model archive inventory mismatch")
        for name in names:
            kind = name.rsplit(".", 1)[-1]
            xml = ET.fromstring(archive.read(name))
            if kind == "urdf":
                check(xml.tag == "robot" and xml.findall("link"), f"invalid URDF {name}")
            elif kind == "sdf":
                check(xml.tag == "sdf" and xml.findall("world/model"), f"invalid SDF {name}")
            else:
                raise ValueError(f"unexpected model type {name}")
            counts[kind] += 1
    check(counts["urdf"] > 0, "no URDF models")
    return counts


def analyze(reference, results):
    rows, report, issues = [], {}, []
    for task in LIMITS:
        old, new = reference / task, results / task
        try:
            ref_hashes, hashes = manifest(old), manifest(new)
            doc = load(old / "summary.json", ref_hashes)
            featured = doc["featured_seed"]
            check(doc["task"] == task and featured in SEEDS, "wrong task or featured seed")
        except Exception as exc:
            issues.append(f"{task} metadata: {exc}")
            continue
        expected_trials = {}
        models = None
        try:
            if (new / "summary.json").is_file():
                summary = load(new / "summary.json", hashes)
                check(summary["task"] == task and summary["featured_seed"] == featured,
                      "summary task or featured seed mismatch")
                if any("trials" in r for r in summary["runs"]):
                    expected_trials = {r["seed"]: r["trials"] for r in summary["runs"]}
                    check(set(expected_trials) == set(SEEDS) and len(summary["runs"]) == 5
                          and all(len(v) == 8 for v in expected_trials.values()), "unexpected trial counts")
                models = model_counts(new, summary, hashes)
        except Exception as exc:
            issues.append(f"{task} replay summary or models: {exc}")
        for seed in SEEDS:
            name = f"{seed}-scenes.json.gz"
            try:
                b = load(new / name, hashes)
                a = load(old / name, ref_hashes)
                for d in (a, b):
                    check(d.get("task", task) == task and d.get("seed", seed) == seed, "wrong task or seed")
                    for key, n in (("shots", 6), ("tests", 2)):
                        check(isinstance(d[key], list) and len(d[key]) == n, f"expected {n} {key}")
                champion = a["shots"][-1]["row"]
            except Exception as exc:
                issues.append(f"{task} {seed}: {exc}")
                continue
            for key in ("shots", "tests"):
                for i, (left, right) in enumerate(zip(a[key], b[key])):
                    try:
                        match = compare_case(task, seed, featured, key, i, left, right, champion)
                        if seed in expected_trials:
                            trial = expected_trials[seed][i if key == "shots" else 6+i]
                            check(all(trial[k] == match[k] for k in ("birth", "id", "case"))
                                  and trial["metrics"] == right["metrics"] and trial["score"] == right["score"]
                                  and trial["same_finish"] is match["same_success"]
                                  and abs(trial["score_delta"]-(right["score"]-left["score"])) <= EPS,
                                  "replay summary disagrees with scenes")
                        rows.append(match)
                    except Exception as exc:
                        issues.append(f"{task} {seed} {key}[{i}]: {exc}")
        group = [r for r in rows if r["task"] == task]
        report[task] = {
            "all": summarize(group), "featured_seed": featured, "model_counts": models,
            "featured": summarize([r for r in group if r["featured"]]),
            "training_winners": summarize([r for r in group if r["sample"] == "shot6"]),
            "test1": summarize([r for r in group if r["case"] == 1]),
            "test2": summarize([r for r in group if r["case"] == 2]),
        }
    expected = len(LIMITS)*len(SEEDS)*8
    return {
        "complete": not issues and len(rows) == expected, "expected": expected,
        "order": ["Experiment 004", "Pyrosim replay"], "abs_tolerance": EPS,
        "comparison": ("Scores and metrics use absolute differences. Poses use Euclidean center distance "
                       "in metres, shortest quaternion angle in radians and component size differences "
                       "in metres. Only common sample times are paired. Different durations or frame "
                       "counts also fail full pose agreement. Test case order is 1 then 2."),
        "overall": summarize(rows), "featured": summarize([r for r in rows if r["featured"]]),
        "tasks": report, "issues": issues, "cases": rows,
    }


def display(report):
    print("Experiment 004 -> Pyrosim. Absolute tolerance", EPS)
    print("Matching cases       n   success   score   metrics   pose   events   scene   all    finishes old/new")
    def show(label, stats):
        names = ("compared", "same_success", "same_score", "same_metrics", "same_pose", "same_events",
                 "same_scene", "same_all")
        print(f"{label:<17}", " ".join(f"{stats[k]:{w}}" for k, w in zip(names, (4, 9, 7, 9, 6, 8, 7, 5))),
              "   ", *stats["successes"], sep=" ")
    for task, group in report["tasks"].items():
        show(task, group["all"])
        show(f"  seed {group['featured_seed']}", group["featured"])
    show("All cases", report["overall"])
    show("Featured cases", report["featured"])
    for label, stats in [(t, g["all"]) for t, g in report["tasks"].items()] + [("Overall", report["overall"])]:
        print(label, "max score delta", stats["max_score_abs"], "max position (m)", stats["max_position_m"],
              "max angle (rad)", stats["max_rotation_rad"], "over 1 mm", stats["position_over_1mm"],
              "lost/gained", stats["lost_success"], stats["gained_success"])
    for r in report["cases"]:
        if not r["same_all"]:
            print(f"{r['task']} {r['seed']} {r['sample']} G{r['birth']} ID {r['id']}",
                  "success", r["success"], "score", r["score"], "changed", r["changed_metrics"],
                  "frames", r["frames"], "first pose change", r["first_pose_difference"],
                  "max position (m)", r["max_position_m"], "events match", r["same_events"])
    for error in report["issues"]:
        print("ERROR", error)
    print("Complete" if report["complete"] else "INCOMPLETE", report["overall"]["compared"], "/", report["expected"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "reference")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--json", action="store_true", help="Include every case in JSON on stdout")
    parser.add_argument("--strict", action="store_true", help="Also fail on valid numerical or outcome differences")
    args = parser.parse_args()
    report = analyze(args.reference, args.results)
    if args.json:
        print(json.dumps(report, allow_nan=False, indent=2))
    else:
        display(report)
    if not report["complete"]:
        return 2
    return int(args.strict and report["overall"]["same_all"] != report["expected"])


if __name__ == "__main__":
    raise SystemExit(main())
