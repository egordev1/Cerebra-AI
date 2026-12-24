#!/usr/bin/env python3
"""Cerebra training calendar. Offline render; optional read-only GitHub refresh.
No credential handling, workflow dispatch, deployment, or repository writes.
Only local JSON/Markdown/SVG output. Requires Python 3.10+; --fetch uses gh CLI.
"""
import argparse, datetime as dt, html, json, math, pathlib, re, subprocess
from collections import defaultdict
HERE=pathlib.Path(__file__).resolve().parent
REPO="egordev1/Cerebra-AI"
MODEL=("Lumina","Uria","Lexia")
TZ=dt.timezone(dt.timedelta(hours=3))
SCHEMAS={"lumina","lumina_v6","lumina_v1","uria","lexia","uria_long","lexia_long","uria_ae","uria_rgb64","uria_matched","uria_foreground","uria_diagnostic","uria_prior"}
BASE=f"https://github.com/{REPO}"
COLORS={"Lumina":"#69e7bb","Uria":"#e6b3ff","Lexia":"#80baff"}
def num(v):
    return v if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>=0 else None
def api(path):
    return subprocess.check_output(["gh","api",path],text=True,timeout=240)
def gh_json(path):
    return json.loads(api(path))
def date_of(row):
    t=row.get("final_utc")
    if not t:return None
    return dt.datetime.fromisoformat(t.replace("Z","+00:00")).astimezone(TZ).date()
def stamp_line(log,marker):
    # The marker is fixed by registry and must precede JSON on a final log line.
    matches=[]
    for line in log.splitlines():
        m=re.match(r"^(\S+) "+re.escape(marker)+r" (\{.*\})\s*$",line)
        if m:
            dt.datetime.fromisoformat(m[1].replace("Z","+00:00"))
            matches.append((m[1],json.loads(m[2])))
    if not matches:raise ValueError("final marker not found: "+marker)
    return matches[-1]
def safe_text(v,limit=220):
    # Never publish prompts, logs, untrusted strings, or arbitrary error text.
    if not isinstance(v,str):return ""
    if any(c in v for c in ("\n","\r","<",">","http:","https:","Bearer ","token=")):return ""
    return v[:limit]
def metric_fraction(d,k,n):
    if not isinstance(d,dict):return None
    a,b=num(d.get(k)),num(d.get(n))
    if a is None or b is None or not b or a>b:return None
    return f"{int(a)}/{int(b)}"
def update_from_log(row,log):
    date,q=stamp_line(log,row["marker"]);s=row["schema"]
    row.update(final_utc=date,optimizer_minutes=None,training_loop_minutes=None,steps=None)
    if s=="lumina":
        row["optimizer_minutes"]=num(q.get("actual_optimizer_minutes"))
        row["steps"]=num(q.get("added_steps"))
        p=q.get("candidate") or q.get("diagnostic") or q.get("diagnostic_last") or {}
        free=p.get("free") or p
        gain=[]
        fa=free.get("fresh_audit")
        if isinstance(fa,dict):
            a=metric_fraction(fa,"passed","total")
            if a:gain.append("Свободный диалог "+a)
        elif num(fa) is not None:gain.append(f"Свободный диалог V9 {int(fa)}/10")
        for label,key,field in (("Операции","operation","exact"),("Контекст","tydi","exact")):
            d=(p.get("instruction_audit") or {}).get(key)
            a=metric_fraction(d,field,"count")
            if a:gain.append(label+" "+a)
        for label,key,field in (("Привязка фактов","binding_audit","exact"),("Естественный контекст","natural_binding_audit","lexical_pass")):
            a=metric_fraction(p.get(key),field,"count")
            if a:gain.append(label+" "+a)
        test="; ".join(gain)
        decision=safe_text(q.get("decision"))
    elif s=="lumina_v6":
        row["optimizer_minutes"]=num(q.get("total_actual_optimizer_minutes"))
        pre=num((q.get("pretraining") or {}).get("steps_added"))
        sft=[int(m[1]) for m in re.finditer(r"V6 SFT (\d+) loss ",log)]
        row["steps"]=pre+max(sft) if pre is not None and sft else None
        test="";decision=""
    elif s=="lumina_v1":
        row["partial_steps"]=num(q.get("step"))
        test="";decision=""
    elif s=="uria":
        sec=num(q.get("train_seconds"))
        row["training_loop_minutes"]=sec/60 if sec is not None else None
        row["steps"]=num(q.get("training_steps"))
        gain=[]
        d=(q.get("shape_diagnostics") or {}).get("after") or q.get("v3_guided") or {}
        for label,k in (("Фигуры","all"),("Heldout","heldout-combo")):
            a=metric_fraction(d.get(k),"all_three","count")
            if a:gain.append(label+" "+a)
        test="; ".join(gain);decision="Экспериментальная версия, не автоматически развёрнута"
    elif s=="uria_foreground":
        sec=num(q.get("optimizer_seconds_new"))
        row["optimizer_minutes"]=sec/60 if sec is not None else None
        row["steps"]=num(q.get("steps_new"))
        test="Только новый B, контроль A архивный; отдельная визуальная оценка";decision="Эксперимент, не развёрнут"
    elif s=="uria_matched":
        secs=q.get("optimizer_seconds",[])
        if isinstance(secs,dict):secs=[secs.get("A",secs.get("A64",secs.get("A16",secs.get("G")))),secs.get("B",secs.get("B256",secs.get("B32",secs.get("D"))))]
        row["optimizer_minutes"]=sum(secs)/60 if len(secs)==2 and all(num(x) is not None for x in secs) else None
        n=num(q.get("steps_per_arm"));row["steps"]=2*n if n is not None else (num(q.get("G_updates"))+num(q.get("D_updates")) if num(q.get("G_updates")) is not None and num(q.get("D_updates")) is not None else None)
        test="Два сопоставимых рукава; оценка отдельно";decision="Эксперимент, не развёрнут"
    elif s=="uria_diagnostic":
        row["optimizer_minutes"]=0;row["steps"]=0;test="Только диагностика";decision="Не обучение"
    elif s=="uria_prior":
        sec=num(q.get("optimizer_seconds"));row["optimizer_minutes"]=sec/60 if sec is not None else None;row["steps"]=num(q.get("steps"));test="Авторегрессионный prior, независимая оценка отдельно";decision="Эксперимент, не развёрнут"
    elif s in ("uria_ae","uria_rgb64"):
        sec=num(q.get("optimizer_seconds"))
        row["optimizer_minutes"]=sec/60 if sec is not None else None
        row["steps"]=num(q.get("steps"))
        test="Реконструкция, не генерация; независимая оценка отдельно";decision="Эксперимент, не развёрнут"
    elif s=="lexia":
        row["optimizer_minutes"]=num(q.get("actual_optimizer_minutes"))
        row["steps"]=num(q.get("updates"))
        h=q.get("heldout") or {};gain=[]
        if isinstance(h,dict):
            for label,k in (("Замороженный тест","frozen"),("Новые задачи","fresh")):
                a=metric_fraction(h.get(k),"passed","total")
                if a:gain.append(label+" "+a)
        test="; ".join(gain);decision=safe_text(q.get("decision")) or "Экспериментальная версия"
    # Preserve verified hand-reviewed historical summary when refreshing same completed report.
    if not row.get("test") or row["test"].startswith("В процессе") or row["test"].startswith("Не подтверждено"):
        row["test"]=test or "Итоговые показатели — в журнале запуска"
    if not row.get("decision") or row["decision"]=="Ожидает проверки":
        row["decision"]=decision or "Отдельная оценка требуется"
    if row["steps"] is not None:
        if int(row["steps"])!=row["steps"]:raise ValueError("noninteger optimizer steps")
        row["steps"]=int(row["steps"])
def refresh_long(row,run):
    """One parent row for a long sequential workflow, never count partial jobs as models.
    Numerical stage accounting remains pending until first actual URIA_V14_SEGMENT report is retrieved and verified.
    Do not use CI wall-clock durations or planned updates as optimizer measurements.
    """
    rid=row["run_id"];jid=row["job_id"]
    jobs=gh_json(f"repos/{REPO}/actions/runs/{rid}/jobs?per_page=100").get("jobs",[])
    if not any(j.get("id")==jid and j.get("run_id")==rid for j in jobs):
        raise ValueError(f"long parent/first segment mismatch: {rid}/{jid}")
    stages=[]
    for j in jobs:
        match=re.fullmatch(r"s(\d{2}) / segment",str(j.get("name","")))
        if match and isinstance(j.get("id"),int) and j.get("run_id")==rid:
            stages.append({"number":int(match[1]),"job_id":j["id"],"status":j.get("status"),"conclusion":j.get("conclusion")})
    stages.sort(key=lambda x:x["number"])
    if len({s["number"] for s in stages})!=len(stages):raise ValueError("duplicate long segment number")
    pg=row.get("stage_progress") or {};planned=pg.get("planned_stages")
    success=sum(s["status"]=="completed" and s["conclusion"]=="success" for s in stages)
    active=next((s["number"] for s in stages if s["status"]=="in_progress"),None)
    plan=next((j for j in jobs if j.get("name") in ("plan","authorize")),{})
    row.update(status=run.get("status"),conclusion=run.get("conclusion"),final_utc=None,optimizer_minutes=None,training_loop_minutes=None,steps=None)
    row["stage_progress"]={"planned_stages":planned,"plan_status":plan.get("status"),"plan_conclusion":plan.get("conclusion"),"successful_stage_jobs":success,"verified_stage_reports":len(row.get("stage_reports",[])),"active_stage":active,"stage_jobs":stages}
    # Active stage reports remain separate from completed-version totals; add each stage exactly once.
    reports={r["stage"]:r for r in row.get("stage_reports",[])}
    for st in stages:
        idx=st["number"]
        if st["status"]!="completed" or st["conclusion"]!="success" or idx in reports:continue
        try:
            ts,q=stamp_line(api(f"repos/{REPO}/actions/jobs/{st['job_id']}/logs"),row["marker"])
            if row["schema"]=="lexia_long":
                assert q["stage"]==idx and num(q["updates_segment"]) is not None and num(q["updates_total"]) is not None and num(q["optimizer_seconds_segment"]) is not None and num(q["optimizer_seconds_total"]) is not None
                if idx>1 and idx-1 not in reports:raise ValueError("missing previous report")
                assert q["updates_total"]==q["updates_segment"]+(reports[idx-1]["global_steps"] if idx>1 else 0)
                assert abs(q["optimizer_seconds_total"]-(q["optimizer_seconds_segment"]+(reports[idx-1]["optimizer_seconds_total"] if idx>1 else 0)))<.01
                assert re.fullmatch(r"[0-9a-f]{64}",q["state_sha"])
                h=q.get("heldout") or {};metrics={}
                for key in ("frozen","fresh"):
                    if isinstance(h.get(key),dict):
                        metrics[key]={k:h[key].get(k) for k in ("passed","total")}
                reports[idx]={"stage":idx,"job_id":st["job_id"],"final_utc":ts,"segment_steps":q["updates_segment"],"global_steps":q["updates_total"],"segment_optimizer_seconds":q["optimizer_seconds_segment"],"optimizer_seconds_total":q["optimizer_seconds_total"],"exact_state_sha256":q["state_sha"],"heldout":metrics}
            else:
                if q["stage"]!=idx or num(q["segment_steps"]) is None or num(q["global_steps"]) is None or num(q["segment_train_seconds"]) is None:raise ValueError("invalid stage report")
                if idx>1 and idx-1 not in reports:raise ValueError("missing previous report")
                assert q["global_steps"]==q["segment_steps"]+(reports[idx-1]["global_steps"] if idx>1 else 0)
                assert re.fullmatch(r"[0-9a-f]{64}",q["exact_state"]["sha256"]) and q["exact_state"]["step"]==q["global_steps"]
                reports[idx]={"stage":idx,"job_id":st["job_id"],"final_utc":ts,"segment_steps":q["segment_steps"],"global_steps":q["global_steps"],"segment_train_seconds":q["segment_train_seconds"],"global_sample_exposures":q["global_sample_exposures"],"exact_state_sha256":q["exact_state"]["sha256"],"ema_checkpoint_sha256":q["ema_snapshot"]["sha256"],"photo_diagnostics":q["photo_diagnostics"],"shape_diagnostics":q["shape_diagnostics"],"object_template_diagnostics":q["object_template_diagnostics"]}
        except (ValueError,KeyError,AssertionError,subprocess.SubprocessError,json.JSONDecodeError):
            continue
    row["stage_reports"]=[reports[k] for k in sorted(reports)]
    row["stage_progress"]["verified_stage_reports"]=len(reports)
    row["test"]=f"Длительный эксперимент: план {planned or '—'} этапов; "+(f"этап {active} выполняется; " if active else "")+f"CI завершённых этапов {success}; проверенных отчётов {len(reports)}."
    if reports:
        last=reports[max(reports)]
        if row["schema"]=="lexia_long":
            mins=sum(x["segment_optimizer_seconds"] for x in reports.values())/60
            row["test"]+=f" Проверено {last['global_steps']} обновлений, {mins:.1f} мин оптимизатора. Частичные метрики не входят в сумму завершённых версий."
        else:
            mins=sum(x["segment_train_seconds"] for x in reports.values())/60
            row["test"]+=f" Проверено {last['global_steps']} обновлений, {mins:.1f} мин цикла, {last['global_sample_exposures']} экспозиций. Частичные метрики не входят в сумму завершённых версий."
    try:
        aa=gh_json(f"repos/{REPO}/actions/runs/{rid}/artifacts?per_page=100")
        row["artifacts"]=[{k:x.get(k) for k in ("id","name","expired","expires_at","digest")} for x in aa.get("artifacts",[]) if isinstance(x.get("id"),int)]
    except (ValueError,subprocess.SubprocessError,json.JSONDecodeError):pass
    row["decision"]="Ожидает проверки"
    return row
def refresh(row):
    rid,jid=row["run_id"],row["job_id"]
    run=gh_json(f"repos/{REPO}/actions/runs/{rid}")
    if run.get("id")!=rid:raise ValueError("run mismatch")
    if row["schema"] in ("uria_long","lexia_long"):return refresh_long(row,run)
    job=gh_json(f"repos/{REPO}/actions/jobs/{jid}")
    if run.get("id")!=rid or job.get("id")!=jid or job.get("run_id")!=rid:
        raise ValueError(f"run/job mismatch: {rid}/{jid}")
    status,conclusion=job.get("status"),job.get("conclusion")
    row.update(status=status,conclusion=conclusion)
    if status=="completed" and conclusion=="success":
        try:update_from_log(row,api(f"repos/{REPO}/actions/jobs/{jid}/logs"))
        except (ValueError,subprocess.SubprocessError,json.JSONDecodeError):
            # Preserve a previously verified snapshot when old logs expire.
            if row.get("final_utc") is None:
                row.update(optimizer_minutes=None,training_loop_minutes=None,steps=None,test="Не подтверждено: финальный журнал недоступен",decision="Оценка неизвестна")
        a=gh_json(f"repos/{REPO}/actions/runs/{rid}/artifacts?per_page=100")
        row["artifacts"]=[{k:x.get(k) for k in ("id","name","expired","expires_at","digest")} for x in a.get("artifacts",[]) if isinstance(x.get("id"),int)]
    else:
        row.update(final_utc=None,optimizer_minutes=None,training_loop_minutes=None,steps=None)
        if not (status=="completed" and (row.get("recovery") or row.get("verified_optimizer_updates")==0)):
            row["test"]="В процессе; не включён в итог" if status!="completed" else "Запуск завершён без успешного отчёта; не включён в итог"
            row["decision"]="Ожидает проверки" if status!="completed" else "Не принят"
    return row
def validate(rows):
    seen=set()
    for r in rows:
        assert r["model"] in MODEL and r["schema"] in SCHEMAS
        assert type(r["run_id"]) is int and r["run_id"]>0 and type(r["job_id"]) is int and r["job_id"]>0
        assert r["run_id"] not in seen;seen.add(r["run_id"])
        assert not any(c in r["version"] for c in "<>\r\n")
        if r["status"]!="completed" or r.get("conclusion")!="success":
            assert r.get("optimizer_minutes") is None and r.get("training_loop_minutes") is None and r.get("steps") is None
        if r.get("final_utc"):date_of(r)
        for k in ("optimizer_minutes","training_loop_minutes","steps"):
            if r.get(k) is not None:assert num(r[k]) is not None
def totals(rows):
    a={"runs":0,"optimizer":0.0,"loop":0.0,"steps":0,"unknown_time":0,"unknown_steps":0}
    for r in rows:
        if r.get("diagnostic_only") or r["status"]!="completed" or r.get("conclusion")!="success" or not r.get("final_utc"):continue
        a["runs"]+=1
        a["optimizer"]+=r.get("optimizer_minutes") or 0
        a["loop"]+=r.get("training_loop_minutes") or 0
        a["steps"]+=r.get("steps") or 0
        a["unknown_time"]+=int(r.get("optimizer_minutes") is None and r.get("training_loop_minutes") is None)
        a["unknown_steps"]+=int(r.get("steps") is None)
    return a
def esc(s):return html.escape(str(s),quote=True)
def fmt(x):return "—" if x is None else f"{x:,.1f}".replace(","," ").replace(".",",")
def integer(x):return "—" if x is None else f"{int(x):,}".replace(","," ")
def shade(c,f):
    base=(27,34,41);target=tuple(int(c[i:i+2],16) for i in (1,3,5))
    return "#"+"".join(f"{round(a+(b-a)*f):02x}" for a,b in zip(base,target))
def render_svg(snap):
    rows=snap["runs"];asof=dt.datetime.fromisoformat(snap["as_of_utc"].replace("Z","+00:00")).astimezone(TZ);today=asof.date()
    by=defaultdict(list)
    for r in rows:
        d=date_of(r)
        if d and r["status"]=="completed" and r.get("conclusion")=="success":by[(r["model"],d)].append(r)
    first=today-dt.timedelta(days=364);start=first-dt.timedelta(days=first.weekday())
    # Calendar itself is annual. Gray cells are unobserved, not a claim of inactivity.
    W,H=1340,1090
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title description"><title id="title">Cerebra AI — календарь обучения</title><desc id="description">Подтверждённое обучение Lumina, Uria, Lexia. Серые дни не проверены.</desc><rect width="100%" height="100%" rx="24" fill="#10161d"/>']
    def rect(x,y,w,h,fill,rx=0,stroke=None):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"'+(f' stroke="{stroke}" stroke-width="1.5"' if stroke else "")+'/>')
    def text(x,y,t,size=16,fill="#eaf2f8",weight=400):
        out.append(f'<text x="{x}" y="{y}" fill="{fill}" font-family="DejaVu Sans, Arial, sans-serif" font-size="{size}" font-weight="{weight}">{esc(t)}</text>')
    rect(32,28,1276,112,"#19232c",18);text(52,70,"CEREBRA AI",32,"#eaf2f8",700);text(52,101,"Календарь фактического обучения · GitHub Actions",20,"#c0d0dc")
    text(840,66,"Снимок обновлён",15,"#8ba5b5");text(840,102,asof.strftime("%d.%m.%Y %H:%M")+" МСК",25,"#eaf2f8",700)
    sx,step,cell=270,18,14;months=("Янв","Фев","Мар","Апр","Май","Июн","Июл","Авг","Сен","Окт","Ноя","Дек")
    total=totals(rows)
    text(36,167,f"{total['runs']} завершённых запусков · {integer(total['steps'])} подтверждённых обновлений",20,"#eaf2f8",700)
    text(36,191,"Годовой вид: дата итогового отчёта (МСК); дни без подтверждённых данных — серые.",15,"#91a6b6")
    for idx,model in enumerate(MODEL):
        y=234+idx*177;color=COLORS[model];mr=[r for r in rows if r["model"]==model];t=totals(mr)
        rect(32,y-24,1276,163,"#18222b",14)
        text(52,y+13,model,26,color,700)
        text(52,y+41,f"{t['runs']} запусков",16,"#c6d5df")
        text(52,y+65,f"{integer(t['steps'])} шагов",16,"#c6d5df")
        val=t["loop"] if model=="Uria" else t["optimizer"]
        text(52,y+90,fmt(val)+" мин"+(" цикла" if model=="Uria" else " оптим."),17,color,700)
        for d in range(7):
            if d in (0,2,4):text(244,y+20+d*18,("Пн","Вт","Ср","Чт","Пт","Сб","Вс")[d],11,"#8097a8")
        for i in range((today-start).days+1):
            day=start+dt.timedelta(days=i);w,d=divmod(i,7)
            if day<first:continue
            if (day.day<=7 and d==0) or day==first:text(sx+w*step,y-2,months[day.month-1],11,"#8097a8")
            group=by.get((model,day),[]);g=totals(group);minutes=g["optimizer"]+g["loop"]
            level=0 if not group else .25 if minutes<=0 else .30 if minutes<25 else .50 if minutes<60 else .72 if minutes<120 else 1.0
            c="#26323d" if not group else shade(color,level)
            if group or day==today:out.append(f'<g><title>{esc(day.isoformat())} · {esc(model)}: '+(f'{g["runs"]} завершено, {fmt(minutes)} мин, {integer(g["steps"])} шагов' if group else "нет подтверждённого отчёта")+'</title>')
            rect(sx+w*step,y+9+d*18,cell,cell,c,3,"#eff8ff" if day==today else None)
            if group or day==today:out.append("</g>")
    rect(32,746,1276,211,"#19232c",14)
    text(52,776,"Последние подтверждённые дни",20,"#eaf2f8",700)
    for i,m in enumerate(MODEL):text(340+i*300,807,m,16,COLORS[m],700)
    days=sorted({d for _,d in by},reverse=True)[:3]
    for i,day in enumerate(days):
        y=838+i*32
        text(52,y,day.strftime("%d.%m.%Y")+(" · сегодня" if day==today else ""),16,"#c6d5df",700 if day==today else 400)
        for j,m in enumerate(MODEL):
            v=totals(by.get((m,day),[]));mins=v["optimizer"]+v["loop"]
            lab=f"{fmt(mins)} мин · {v['runs']} зап." if v["runs"] else "—"
            text(340+j*300,y,lab,16,COLORS[m] if v["runs"] else "#8097a8")
    active=[r for r in rows if r["status"]!="completed" or not r.get("final_utc")]
    text(52,943,"В процессе: "+(", ".join(r["model"]+" "+r["version"]+(f" (этап {r['stage_progress']['active_stage']}/{r['stage_progress']['planned_stages']})" if (r.get("stage_progress") or {}).get("active_stage") else "") for r in active) or "нет"),15,"#a7bccb")
    y=984
    text(36,y,"Интенсивность",16,"#adbfcc",700)
    for i,f in enumerate((0,.30,.50,.72,1.0)):rect(192+i*21,y-14,16,16,"#26323d" if f==0 else shade(COLORS["Lumina"],f),3)
    text(306,y,"нет данных → ≥120 мин; контур = сегодня",14,"#a4b8c5")
    text(36,1018,"Lumina и Lexia: чистое время оптимизатора; Uria: измеренный цикл обучения (train_seconds).",14,"#9db0bf")
    text(36,1046,"Активные запуски не добавляют минут и шагов. Полные тесты, отчёты и артефакты — в README календаря.",14,"#9db0bf")
    return "".join(out)+"</svg>\n"
def release_label(r,snap):
    if snap.get("production",{}).get(r["model"])==r["version"]:return "Рабочая версия (отдельное решение)"
    if r["model"]=="Lexia":return "Экспериментальная; не развёрнута"
    return "Эксперимент; развёртывание не подтверждено"
def rowlink(r):return f"[{r['version']}]({BASE}/actions/runs/{r['run_id']})"
def artifacts(r):
    vals=[]
    for a in r.get("artifacts",[]):
        if not a.get("expired") and isinstance(a.get("id"),int):
            label="PNG/отчёт" if ("raw" in str(a.get("name","")).lower() or "images" in str(a.get("name","")).lower()) else "архив"
            vals.append(f"[{label}]({BASE}/actions/runs/{r['run_id']}/artifacts/{a['id']})")
    return " · ".join(vals) or "—"
def mdcell(s):return str(s).replace("|","／").replace("\n"," ")
def render_md(snap):
    rows=snap["runs"];asof=dt.datetime.fromisoformat(snap["as_of_utc"].replace("Z","+00:00")).astimezone(TZ);t=totals(rows)
    lines=["# Календарь обучения Cerebra AI","","![Годовой календарь обучения](calendar.svg)","","[**Открыть интерактивный календарь (GitHub Pages)**](https://egordev1.github.io/Cerebra-AI/training-calendar/)","",f"**Обновлено: {asof:%d.%m.%Y %H:%M} МСК (UTC+3).**", "",
      f"Подтверждено **{t['runs']} успешных запусков**, **{integer(t['steps'])}** измеренных обновлений весов. Чистое время оптимизатора Lumina/Lexia — **{fmt(t['optimizer'])} мин**; Uria отдельно — **{fmt(t['loop'])} мин** измеренного цикла обучения.","",
      "Это календарь **реального обучения**, а не GitHub commits. При переходе через полночь весь запуск отнесён к дате итогового отчёта: точное распределение времени по дням не измерено. Серый день означает отсутствие проверенного отчёта в этом реестре, не отсутствие обучения. Исторический реестр неполный. Неизмеренные минуты или шаги показаны как «—». Активные/неуспешные запуски не включаются в суммы.","",
      "## Итог по моделям","", "| Модель | Завершено | Оптимизатор, мин | Цикл обучения, мин | Подтверждённые шаги |","|---|---:|---:|---:|---:|"]
    for m in MODEL:
        t=totals([r for r in rows if r["model"]==m])
        lines.append(f"| {m} | {t['runs']} | {fmt(t['optimizer']) if m!='Uria' else '—'} | {fmt(t['loop']) if m=='Uria' else '—'} | {integer(t['steps'])} |")
    lines+=["","## Дни и отчёты","","Тесты разных версий могут иметь разные наборы и знаменатели. Успешный CI не означает допуск к серверу. Ссылка версии ведёт в оригинальный Actions, ссылки архива/PNG — к исходным публичным артефактам (GitHub может потребовать вход; они ограничены сроком хранения)."]
    dates=sorted({date_of(r) for r in rows if date_of(r)},reverse=True)
    for day in dates:
        lines+=["",f"### {day:%d.%m.%Y} — завершено (МСК)","", "| Модель | Запуски | Оптимизатор, мин | Цикл, мин | Шаги |","|---|---:|---:|---:|---:|"]
        group=[r for r in rows if date_of(r)==day]
        for m in MODEL:
            a=[r for r in group if r["model"]==m];g=totals(a)
            if not a:continue
            lines.append(f"| {m} | {g['runs']} | {fmt(g['optimizer']) if any(r.get('optimizer_minutes') is not None for r in a) else '—'} | {fmt(g['loop']) if any(r.get('training_loop_minutes') is not None for r in a) else '—'} | {integer(g['steps']) if any(r.get('steps') is not None for r in a) else '—'} |")
        lines+=["","| Модель / версия | Мин.¹ | Шаги | Проверенный тест | Статус версии | Отчёт и файлы |","|---|---:|---:|---|---|---|"]
        for r in sorted(group,key=lambda x:(MODEL.index(x["model"]),x["final_utc"])):
            minute=r.get("optimizer_minutes");kind=" оптим." if minute is not None else ""
            if minute is None and r.get("training_loop_minutes") is not None:minute=r["training_loop_minutes"];kind=" цикл"
            step=integer(r.get("steps")) if r.get("steps") is not None else (f"≥{integer(r['partial_steps'])} SFT" if r.get("partial_steps") else "—")
            report=f"[журнал задания]({BASE}/actions/runs/{r['run_id']}/job/{r['job_id']})"
            lines.append(f"| {r['model']} {rowlink(r)} | {fmt(minute)}{kind} | {step} | {mdcell(r['test'])} | {release_label(r,snap)} | {report} · {artifacts(r)} |")
    lines+=["","¹ Чистый оптимизатор и цикл обучения — разные определения времени.","","## Активные/ожидающие проверки","", "| Модель | Запуск | Статус снимка |","|---|---|---|"]
    for r in rows:
        if r["status"]!="completed" or r.get("conclusion")!="success" or not r.get("final_utc"):
            status=f"{r['status']} / {r.get('conclusion') or 'не завершён'}"
            if r.get("stage_progress"):
                status+="; "+mdcell(r.get("test",""))
                for st in r["stage_progress"].get("stage_jobs",[]):
                    status+=f" · [этап {st['number']}]({BASE}/actions/runs/{r['run_id']}/job/{st['job_id']})"
                status+=" · "+artifacts(r)
            if r.get("verified_optimizer_updates")==0:
                status+="; "+mdcell(r.get("test",""))
            if r.get("recovery"):
                status+="; "+mdcell(r.get("test",""))+" · "+artifacts(r)
            lines.append(f"| {r['model']} | {rowlink(r)} | {status} |")
    if snap.get("local_experiments"):
        lines += ["", "## Локальные эксперименты (отдельно от GitHub Actions)", ""]
        for local in snap["local_experiments"]:
            steps=local.get("steps");seconds=local.get("optimizer_seconds")
            metric=(f"{steps} шагов / {seconds/60:.3f} мин. " if isinstance(steps,int) and isinstance(seconds,(int,float)) else "")
            lines.append(f"- **{local['model']} {local['version']}**: {local['status']}; "+metric+mdcell(local.get("test","")))
    lines+=["","## Обновление","", "Без Python-пакетов и без запуска обучения: из корня репозитория:", "", "```bash","python docs/training-calendar/refresh.py","python docs/training-calendar/refresh.py --fetch","python docs/training-calendar/refresh.py --fetch --only 51235180504 --only 51241034895 --only 51235452990","```","","`--fetch` использует установленный GitHub CLI (`gh`) и текущий доступ только для чтения метаданных, журналов и артефактов. В коде нет токенов. Для добавления нового проверяемого запуска:", "", "```bash","python docs/training-calendar/refresh.py --add Lumina V16 RUN_ID JOB_ID V16_FINAL_SUMMARY lumina --fetch","```","","Замените RUN_ID и JOB_ID на точные числовые ID. Схемы: `lumina`, `lexia`, `uria`; `uria_long` и `lexia_long` регистрируют только один родительский длительный запуск, показывает этапы и не начисляет измерения до проверки итоговых отчётов. Для обычных запусков маркер берётся из фактической строки финального JSON-отчёта. Повторный запуск с тем же ID не дублирует запись. Если журнал недоступен, новая метрика остаётся неизвестной; ранее проверенные данные сохраняются. Поле `production` в снимке меняется отдельно после подтверждённого развёртывания; refresh не назначает рабочие версии. Скрипт обновляет только локальные `snapshot.json`, `README.md`, `calendar.svg`, не выполняет Git push, workflow dispatch или deploy.","","**Источники:** [журнал Actions репозитория]("+BASE+"/actions), первичные отчёты и ссылки выше. JSON-снимок — [snapshot.json](snapshot.json)."]
    return "\n".join(lines)+"\n"
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--fetch",action="store_true");p.add_argument("--add",action="append",nargs=6,metavar=("MODEL","VERSION","RUN_ID","JOB_ID","MARKER","SCHEMA"));p.add_argument("--only",action="append",type=int,help="Refresh only these run IDs; omit for all");p.add_argument("--dir",type=pathlib.Path,default=HERE);a=p.parse_args()
    path=a.dir/"snapshot.json";snap=json.loads(path.read_text(encoding="utf-8"));rows=snap["runs"]
    if a.add and not a.fetch:p.error("--add requires --fetch to independently verify metadata")
    for model,version,rid,jid,marker,schema in a.add or []:
        rid,jid=int(rid),int(jid)
        if model not in MODEL or schema not in SCHEMAS or not re.fullmatch(r"[A-Z0-9_ ]{3,64}",marker):p.error("invalid model/schema/marker")
        existing=[x for x in rows if x["run_id"]==rid]
        if existing:
            if len(existing)!=1 or (existing[0]["job_id"],existing[0]["model"],existing[0]["version"],existing[0]["schema"],existing[0]["marker"])!=(jid,model,version,schema,marker):p.error("run already registered with different identity")
            continue
        rows.append(dict(model=model,version=version,run_id=rid,job_id=jid,status="unknown",conclusion=None,final_utc=None,optimizer_minutes=None,training_loop_minutes=None,steps=None,test="",decision="Ожидает проверки",marker=marker,schema=schema))
    validate(rows)
    if a.fetch:
        for r in rows:
            if a.only and r["run_id"] not in a.only and not any(int(x[2])==r["run_id"] for x in a.add or []):continue
            refresh(r)
        snap["as_of_utc"]=dt.datetime.now(dt.timezone.utc).isoformat()
        validate(rows)
    a.dir.mkdir(parents=True,exist_ok=True)
    for name,value in (("snapshot.json",json.dumps(snap,ensure_ascii=False,indent=2)+"\n"),("calendar.svg",render_svg(snap)),("README.md",render_md(snap))):
        dest=a.dir/name;temp=dest.with_suffix(dest.suffix+".tmp");temp.write_text(value,encoding="utf-8");temp.replace(dest)
if __name__=="__main__":main()
