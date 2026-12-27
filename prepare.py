import json
import zipfile
import re
from pathlib import Path
import numpy as np
import pandas as pd

PATHS = "roll_die is_first_bigger first_and_last perimeter roll_die_2 perimeter_2 only_even".split()
SEC = "Seconds from start"
TEXT = "Selection or submitted answer"


def rate(s):
    return s.eq("Accepted").mean()


def practice(rows, events):
    # The shorter version skips P3. I use the page name to match each problem.
    sliders = {}
    for i, path in enumerate(PATHS, 1):
        page = sorted([e for e in events if (e.get("page_data") or {}).get("pathname") == "/" + path],
                      key=lambda e: e["timestamp"])
        if not page:
            if i != 3:
                raise ValueError("Missing practice page")
            continue
        # The first slider record is automatic.
        sliders[i] = [(e["timestamp"] - page[0]["timestamp"]) / 1000 for e in page
                      if e.get("event_type") == "runtime_slider"][1:]
    assert set(rows.Problem) == set(sliders)
    a = rows.sort_values(["Problem", "Attempt no."], kind="stable")
    # Only use clearly rated attempts for the two accuracy measures.
    valid = a[a.Result.isin(["Accepted", "Retry"])]
    ans = a[(a.Type == "Answer") & (a.Result != "Excluded")][TEXT].dropna().astype(str)
    first = a.drop_duplicates(["Problem", "Stage"])
    first_time = a.groupby("Problem")[SEC].min()
    # Look at the next attempt in the same part of the same problem.
    gaps, recover, repeat = [], [], []
    for _, stage in a.groupby(["Problem", "Stage"]):
        items = stage.to_dict("records")
        for u, v in zip(items, items[1:]):
            if "Excluded" not in (u["Result"], v["Result"]) and v[SEC] >= u[SEC]:
                gaps.append(v[SEC] - u[SEC])
            if u["Result"] == "Retry" and v["Result"] in ("Accepted", "Retry"):
                recover.append(v["Result"] == "Accepted")
                if u["Type"] == "Click" and pd.notna(u[TEXT]) and pd.notna(v[TEXT]):
                    repeat.append(v["Result"] == "Retry" and str(u[TEXT]).strip() == str(v[TEXT]).strip())
 
    # P3 isn't included here so everyone has the same early and late problems.
    def phase(problems):
        return rate(first[first.Problem.isin(problems)].Result)
 
    # code_cue looks for numbers, operators, names with underscores or Python words.
    return dict(click_rate=rate(valid[valid.Type == "Click"].Result),
                answer_rate=rate(valid[valid.Type == "Answer"].Result),
                first_seconds=first_time.median(),
                retry_seconds=np.median(gaps) if gaps else np.nan,
                word_count=ans.str.split().str.len().median(),
                code_cue=ans.str.contains(r"\d|[<>=+%*/]|\w_\w|\b(?:if|else|return|for|while|import|print|range)\b",
                                          flags=re.I).mean(),
                slider_use=np.mean([bool(t) for t in sliders.values()]),
                early_slider=np.mean([any(x < first_time[i] for x in t) for i,t in sliders.items()]),
                recovery=np.mean(recover) if recover else np.nan,
                repeat_choice=np.mean(repeat) if repeat else np.nan,
                early_first=phase([1,2,4]), late_first=phase([5,6,7]),
                pages=len(sliders), stages=len(first), first_right=first.Result.eq("Accepted").sum(),
                next_right=sum(recover), next_wrong=len(recover)-sum(recover))




def page(e):
    return (e.get("page_data") or {}).get("pathname")


def tutor_result(event, kind):
    # The tutor's decision is not an independent grade.
    response = event.get("response")
    if isinstance(response, list):
        response = response[0] if response else None
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except ValueError:
            return "Excluded"
    if not isinstance(response, dict) or event.get("error_message"):
        return "Excluded"
    key = "step2_asked_to_try_again" if kind == "Click" else "step2_has_question_been_answered"
    flag = str(response.get(key)).lower()
    if flag not in ("true","false"):
        return "Excluded"
    accepted = flag == ("false" if kind == "Click" else "true")
    return "Accepted" if accepted else "Retry"


def read_attempts(events):
    rows = []
    for number, name in enumerate(PATHS,1):
        times = [e["timestamp"] for e in events if page(e)=="/"+name]
        if not times:
            continue
        start, end = min(times), max(times)
        for e in events:
            stage = e.get("endpoint","")
            if not stage.startswith(("feedback.","conversational.")):
                continue
            time = e["start_timestamp"]
            if not start <= time <= end:
                continue
            prompt = e["prompt"]
            if stage.startswith("conversational."):
                kind = "Answer"
                value = prompt[-1]["parts"][0]["text"] or None
            else:
                kind = "Click"
                step = re.search(r"chose the step with index (\d+)",prompt)
                choice = re.search(r"chose to click on the part that said:? (.*)",prompt)
                value = step[1] if step else (choice[1].strip() if choice else None)
            rows.append({"Problem":number, "Stage":stage, "Type":kind,
                         "Result":tutor_result(e,kind), "Attempt no.":time,
                         SEC:round((time-start)/1000,3), TEXT:value})
    return pd.DataFrame(rows)


def normalize(code):
    # Ignore comments and formatting in valid Python. Never run participant code.
    import ast
    try:
        return ast.dump(ast.parse(code))
    except SyntaxError:
        return code.strip()


def edit_target(code, task):
    # Compare the relevant source lines, not whether a fix passed.
    if task == "first_even":
        pattern = r"^(?:for\b|return\b(?!\s*None\b))"
    else:
        pattern = r"^(?:if|elif)\b"
    return [re.sub(r"\s+","",line.split("#")[0])
            for line in code.splitlines() if re.match(pattern,line.strip())]


def post_test(events):
    expected = {"first_even":["None","2","38"], "sum_smaller":["0","4","4"]}
    cutoff = max(e["timestamp"] for e in events if page(e) in ["/"+p for p in PATHS])
    task = None
    versions = []
    first_edit = np.nan
    seconds = np.nan
    tests = 0
    regression = 0
    for e in events:
        if e["timestamp"] <= cutoff or page(e) != "/debug_code":
            continue
        if e.get("event_type") == "starting_test":
            code = e["data"]
            if not versions:
                task = next(name for name in expected if "def "+name in code)
                start = e["timestamp"]
                original = edit_target(code,task)
            version = normalize(code)
            if version not in versions:
                versions.append(version)
                if len(versions)==2:
                    first_edit = int(edit_target(code,task) != original)
        if task and e.get("event_type") == "ran_test":
            result = [str(v.get("return_out")) for v in e["data"] if isinstance(v,dict)]
            if len(result)!=3:
                continue
            tests += 1
            if result[:2] != expected[task][:2]:
                regression = 1
            if result == expected[task]:
                seconds = round((e["timestamp"]-start)/1000,3)
                break
    passed = int(pd.notna(seconds)) if tests else np.nan
    edits = len(versions)-1
    group = np.nan
    if tests and not (passed and edits==0):
        group = 0 if not passed else (1 if edits>1 else 2)
    return dict(group=group, passed=passed, seconds=seconds, first_edit=first_edit,
                regression=regression if tests else np.nan, task=task, edits=edits, tests=tests)


folder = Path(__file__).resolve().parent.parent
files = list((folder/"data").glob("compiled_logs*.zip"))
if len(files) != 1:
    raise SystemExit("Put exactly one original compiled_logs zip in the data folder.")
inputs, outcomes, counts = [], [], []
with zipfile.ZipFile(files[0]) as logs:
    names = sorted(n for n in logs.namelist() if n.endswith(".json") and "__MACOSX" not in n)
    ids = [Path(n).stem.split("_")[-1] for n in names]
    assert len(names) == len(set(ids)) and names
    for number, name in enumerate(names,1):
        events = sorted(json.loads(logs.read(name)),key=lambda e:e["timestamp"])
        attempts = read_attempts(events)
        inputs.append({"row":number, **practice(attempts,events)})
        outcomes.append({"row":number, **post_test(events)})
        for (problem,kind),g in attempts.groupby(["Problem","Type"]):
            counts.append(dict(row=number, problem=problem, kind=kind,
                               accepted=sum(g.Result=="Accepted"), retry=sum(g.Result=="Retry"),
                               excluded=sum(g.Result=="Excluded")))
output = folder/"ten_private"
output.mkdir(exist_ok=True)
pd.DataFrame(inputs).to_csv(output/"practice.csv",index=False)
pd.DataFrame(outcomes).to_csv(output/"outcomes.csv",index=False)
pd.DataFrame(counts).to_csv(output/"counts.csv",index=False)
print("Read",len(names),"students from",files[0].name)
print(pd.DataFrame(counts).groupby("kind")[["accepted","retry","excluded"]].sum())
print(pd.DataFrame(outcomes).count())
