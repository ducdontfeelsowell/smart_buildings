from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.opc.constants import RELATIONSHIP_TYPE as RT


OUT = r"C:\Users\admin\PycharmProjects\Smart_Buildings\reports\smart_buildings_controller_methods_code_scan.docx"

SOURCES = {
    "competition": "https://www.kaggle.com/competitions/neurips-2026-smart-buildings/code",
    "sitraka": "https://www.kaggle.com/code/sitrakamatthew/smart-buildings-simple-rule-policy",
    "nmindui": "https://www.kaggle.com/code/nmindui/smartbuildingbynmindui",
    "arsen": "https://www.kaggle.com/code/arsen123/smart-buildings-causal-adaptive-hvac",
    "masum": "https://www.kaggle.com/code/masumhuq/sb26-rls-cold-standby-v1",
    "penguin": "https://www.kaggle.com/code/penguin069/smart-buildings-hot-loop-full-nov14",
    "junior": "https://www.kaggle.com/code/mohitnehete2005/smart-buildings-apex-sovereign-v8",
    "ppo": "https://www.kaggle.com/code/alexchilton/yes-rl-can-run-a-building-residual-ppo",
}


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top=90, start=100, bottom=90, end=100):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn("w:" + m))
        if node is None:
            node = OxmlElement("w:" + m)
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def hyperlink(paragraph, label, url, bold=False):
    rid = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), rid)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    props.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    props.append(underline)
    if bold:
        props.append(OxmlElement("w:b"))
    run.append(props)
    text = OxmlElement("w:t")
    text.text = label
    run.append(text)
    h.append(run)
    paragraph._p.append(h)


def add_text(doc, text, style=None, bold_prefix=None):
    p = doc.add_paragraph(style=style)
    if bold_prefix and text.startswith(bold_prefix):
        p.add_run(bold_prefix).bold = True
        p.add_run(text[len(bold_prefix):])
    else:
        p.add_run(text)
    return p


def add_bullet(doc, label, text):
    p = doc.add_paragraph(style="List Bullet")
    r = p.add_run(label)
    r.bold = True
    p.add_run(text)
    return p


def add_source_line(doc, author, title, key):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(author + ", “")
    r.bold = True
    hyperlink(p, title, SOURCES[key], bold=True)
    p.add_run('.”')
    return p


doc = Document()
sec = doc.sections[0]
sec.top_margin = Inches(0.8)
sec.bottom_margin = Inches(0.8)
sec.left_margin = Inches(0.85)
sec.right_margin = Inches(0.85)

styles = doc.styles
for name in ("Normal", "Title", "Heading 1", "Heading 2", "List Bullet"):
    style = styles[name]
    style.font.name = "Times New Roman"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
styles["Normal"].font.size = Pt(11.5)
styles["Normal"].paragraph_format.line_spacing = 1.08
styles["Normal"].paragraph_format.space_after = Pt(6)
styles["Title"].font.size = Pt(19)
styles["Title"].font.bold = True
styles["Title"].font.color.rgb = RGBColor(0, 0, 0)
styles["Title"].paragraph_format.space_after = Pt(5)
for name in ("Heading 1", "Heading 2"):
    styles[name].font.color.rgb = RGBColor(0, 0, 0)
    styles[name].font.bold = True
styles["Heading 1"].font.size = Pt(15)
styles["Heading 1"].paragraph_format.space_before = Pt(13)
styles["Heading 1"].paragraph_format.space_after = Pt(5)
styles["Heading 1"].paragraph_format.keep_with_next = True
styles["Heading 2"].font.size = Pt(12.5)
styles["Heading 2"].paragraph_format.space_before = Pt(8)
styles["Heading 2"].paragraph_format.space_after = Pt(4)
styles["Heading 2"].paragraph_format.keep_with_next = True
styles["List Bullet"].font.size = Pt(11.5)
styles["List Bullet"].paragraph_format.left_indent = Inches(0.24)
styles["List Bullet"].paragraph_format.first_line_indent = Inches(-0.16)
styles["List Bullet"].paragraph_format.space_after = Pt(3)

for border in styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
    border.set(qn("w:val"), "nil")

p = doc.add_paragraph(style="Title")
p.add_run("Smart Buildings Competition")
p = doc.add_paragraph()
p.paragraph_format.space_after = Pt(13)
r = p.add_run("Deterministic control rules in the public Code tab")
r.font.size = Pt(14)
r.bold = True
p = doc.add_paragraph()
p.paragraph_format.space_after = Pt(13)
p.add_run("Notebook review dated 3 December 2026. Sample of six publicly visible controllers; source code and notebook explanations reviewed.")

doc.add_heading("What the strongest rule based entries are doing", level=1)
add_text(doc, "Across these examples, the recurring design is a layered controller: use the comfort schedule to decide when temperatures matter, predict how slowly zones respond, request only the needed heating or cooling, then choose air handler and pump settings that deliver it with low fan, pump, gas, and carbon cost. The specific implementations range from fixed feedback rules to small online models and action searches.")
add_text(doc, "“Deterministic” needs a little care here. In this report it means the same observed history leads to the same action calculation. Some controllers update a thermal model or timing estimate online with recursive least squares or a fixed adaptation rule. That is learning about the plant from its live observations; it is different from training a policy with reinforcement learning. Six rule based or deterministically adaptive notebooks are profiled below, followed by a separate, detailed profile of the learned PPO hybrid.")

doc.add_heading("At a glance", level=1)
table = doc.add_table(rows=1, cols=3)
table.alignment = WD_TABLE_ALIGNMENT.CENTER
table.autofit = False
widths = [Inches(1.75), Inches(3.25), Inches(1.65)]
for i, label in enumerate(("Author and notebook", "Control rule that stands out", "Method and caution")):
    cell = table.rows[0].cells[i]
    cell.width = widths[i]
    cell.text = label
    set_cell_shading(cell, "24476B")
    set_cell_margins(cell)
    for run in cell.paragraphs[0].runs:
        run.bold = True
        run.font.color.rgb = RGBColor(255, 255, 255)
        run.font.size = Pt(9.5)
for author, title, key, rule, kind in [
    ("Sitraka_Forler", "Simple Rule Policy", "sitraka", "Comfort-aware zone effort; preheat by estimated recovery time; minimum required fan and pump effort.", "Handwritten feedback rules; lead time adapts from daily readiness."),
    ("nmindui", "Heat-Balance Dispatch + Thermal Occupancy Sensing", "nmindui", "Online zone heat balance plus a grid search over air handler operating points; infer empty rooms from count and temperature changes.", "Online system identification; no pretrained weights or hidden state claimed."),
    ("Arsen Zakaryan", "Causal Adaptive HVAC", "arsen", "Bounded RLS dynamics, one-step lag correction, size-scaled comfort margin and heat-arrival lead; early heat only for cold AHU groups.", "Online model adaptation; notebook cautions its small validation suite is not an unbiased estimate."),
    ("Masum Huq", "RLS Cold Standby V1", "masum", "When building is confirmed empty and coldest outdoor sensor is below 265 K, raise standby temperature floor from 274 K to 282 K.", "One-rule transplant onto an RLS controller; reported evidence is 12 local scenarios."),
    ("Penguin", "Hot Loop Full Nov14", "penguin", "Increase circulation only through already saturated coils, checking delivered heat and extra pump cost against a command-based gas bill.", "Deterministic; explicitly depends on reservoir accounting and does not reduce physical heat demand."),
    ("JuniorParadox (Mohit Nehete)", "Apex Sovereign V8", "junior", "Comfort margin and minimum pump head, with climate-dependent hot-water storage floors and saturation-triggered recharge.", "Deterministic inherited policy; its 350/310 K sawtooth explicitly exploits old gas-billing behavior."),
    ("Alex Chilton", "Yes, RL Can Run a Building: Residual PPO", "ppo", "Train PPO to adjust a PI and schedule rule with learned corrections to zone, AHU, and plant settings.", "Learned hybrid; authors report nonmonotonic training, cold-climate failures, and old-bill exploit discovery."),
]:
    row = table.add_row()
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    cells = row.cells
    for i, w in enumerate(widths):
        cells[i].width = w
        cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
        set_cell_margins(cells[i])
    cells[0].text = ""
    pp = cells[0].paragraphs[0]
    rr = pp.add_run(author + "\n")
    rr.bold = True
    hyperlink(pp, title, SOURCES[key])
    cells[1].text = rule
    cells[2].text = kind
    for c in cells:
        for p0 in c.paragraphs:
            p0.paragraph_format.space_after = Pt(1)
            p0.paragraph_format.line_spacing = 1.0
            for run in p0.runs:
                run.font.size = Pt(9.3)
    if len(table.rows) % 2 == 0:
        for c in cells:
            set_cell_shading(c, "EEF3F7")

doc.add_heading("Detailed controller rules", level=1)

doc.add_heading("1. Sitraka_Forler, a direct schedule and feedback policy", level=2)
add_source_line(doc, "Sitraka_Forler", "Smart Buildings 2026: a simple rule based policy", "sitraka")
add_text(doc, "This is the clearest “start here” example: the author says it is hand written from the simulator rules, without a learned policy. It reads building metadata for zones, AHUs, schedules, action ranges, and observation indices rather than hard coding one building’s layout.")
add_bullet(doc, "Decide when comfort matters. ", "During weekday comfort hours, aim 0.5 K inside each comfort boundary. At other times, keep a broad 288–301 K guard band. If occupancy stays zero for 1.5 hours after comfort begins, treat the day as a holiday and remain in the guard band.")
add_bullet(doc, "Start conditioning based on recovery time. ", "Estimate time to target using 1.5 K per hour plus a 0.5-hour lead. The notebook also updates the next day’s lead from whether a zone became ready too early or too late. The update is a fixed rule, not a trained policy.")
add_bullet(doc, "Use one bounded effort per zone. ", "An integral effort accumulates while the zone misses its target, then slowly decays inside the band. Positive effort opens reheat first while keeping the damper at minimum; only if needed does it increase hot discharge airflow. Negative effort closes reheat and increases cold airflow.")
add_bullet(doc, "Choose the least costly AHU settings that serve demand. ", "Turn an AHU off when its zones need nothing. Otherwise use the lowest static pressure that lets the most demanding zone get its flow. Use cold supply air when cooling is needed and a high supply temperature otherwise. Shift recirculation toward return air when outdoor air is worse; use cooler outdoor air for economizer cooling.")
add_bullet(doc, "Run hot water only for a call. ", "Hold water near 350 K, run the pump only while a reheat valve is open, and size differential pressure to the largest valve demand. The notebook’s rationale is that hot water can deliver the same heat at lower flow, reducing pump power.")
add_text(doc, "Useful detail: the code fixes only a small parameter set, including a 0.5 K comfort margin, a 288–301 K guard band, and bounded heating/cooling flow. The author reports checking 30 training scenarios, but explicitly warns that hidden buildings and weather differ; one local-results station table is blank. Treat its tuning evidence as limited, not a general performance guarantee.")

doc.add_heading("2. nmindui, model based dispatch and occupancy inference", level=2)
add_source_line(doc, "nmindui", "Smart Buildings: Heat-Balance Dispatch + Thermal Occupancy Sensing", "nmindui")
add_text(doc, "This entry derives a compact per-zone thermal balance from public simulator equations, then combines it with explicit operating-point selection. It says the model is identified online and used to compensate for the one-step delay in the measured zone temperature. The notebook says it uses public metadata and current/past observations only, with no pretrained weights, hidden simulator state, or occupancy random-number replay.")
add_bullet(doc, "Search AHU choices explicitly. ", "For each air handler, enumerate combinations of fan pressure, supply temperature, and recirculation, including an off option. For each candidate, solve damper and coil duty in closed form, compute a fuel-weighted cost, and choose the lowest-cost feasible operating point. Set hot-water pump pressure to the coil needing the most head.")
add_bullet(doc, "Adapt startup from yesterday’s observed response. ", "Preheat and precool timing changes day by day based on how quickly zones responded, rather than using one fixed start time for all rooms.")
add_bullet(doc, "Infer vacancy conservatively. ", "The whole-building head count reveals when and how many people leave. A one-step temperature residual, using roughly 70 W per person as the assumed heat signature, helps identify which zone emptied. Relax comfort only after enough occupants are assigned; ignore ambiguous assignments and disable the layer when data look abnormal.")
add_text(doc, "Why it is interesting: it turns a few physical relationships into a small discrete search problem, rather than relying on a large trained policy. Its central risk is model quality: heat-balance estimates and occupancy attribution can be wrong, so the notebook’s conservative fallback behavior matters as much as its optimizer.")

doc.add_heading("3. Arsen Zakaryan, bounded RLS with a cold-start supervisor", level=2)
add_source_line(doc, "Arsen Zakaryan", "Smart Buildings Causal Adaptive HVAC", "arsen")
add_text(doc, "The notebook’s scored baseline is a compact controller with per-zone bounded recursive least squares (RLS). RLS updates a model of zone response from actions and observations; it does not train an action policy using reward. The controller uses a one-step predictor for the public sensor delay, then searches feasible supply temperature, recirculation, pressure, damper, and reheat settings.")
add_bullet(doc, "Bound the learned drift. ", "The described supervisor widens the allowed cold-drift envelope to −8 K, with size-scaled comfort margins and a 15-minute heat-arrival lead. The goal is to avoid unsafe extrapolation while giving larger zones more appropriate reserves.")
add_bullet(doc, "Preheat selectively. ", "Start up to two hours early only for an AHU group whose observed mean is more than 6 K below comfort. Leave already warm groups on the original schedule. Gate the schedule using the public weekday cyclic sensor.")
add_bullet(doc, "Keep state causal and local. ", "Use only current/past observations and public runtime metadata; reset controller state for each scenario. The author says there are no hidden labels used as training targets.")
add_text(doc, "Evaluation caution from the author: the 7-pair local development set is reused and is not an unbiased estimate for unseen buildings. The reported gain from the later two-hour recovery extension is concentrated in the coldest case; several cases regress and hot Phoenix is unchanged. Earlier and later notebook versions also have different scenario coverage, so their aggregate means should not be compared without matched scenarios.")

doc.add_heading("4. Masum Huq, one cold-night standby adjustment", level=2)
add_source_line(doc, "Masum Huq", "NeurIPS 2026 Smart Buildings | Bounded RLS + cold-night standby floor", "masum")
add_text(doc, "This notebook is unusually easy to isolate: its own description says it banks the ApexZeroRegretV28 RLS controller and adds one lever. The subclass changes only the lower temperature bound during confirmed-empty standby.")
add_bullet(doc, "Cold trigger. ", "When the building is confirmed empty, find the minimum outdoor temperature across AHUs. If it is below 265 K, raise the standby lower-temperature floor from 274 K to 282 K. Otherwise leave the inherited controller unchanged.")
add_bullet(doc, "Intended effect. ", "The author targets the cold early-morning start around 06:00, on the premise that letting the building coast colder overnight creates nearly all occupied-hour comfort loss in the coldest scenarios.")
add_text(doc, "This is not a new general control architecture; it is a simple, testable supervisory rule atop an adaptive RLS base. The notebook reports a 12-scenario local spread across six buildings and two climates. The Kaggle detail page showed a public score of 0.01006 for version 2 at review time, but the score is not used here to compare controllers because versions and evaluation snapshots differ.")

doc.add_heading("5. Penguin, saturation targeted hot-loop circulation", level=2)
add_source_line(doc, "Penguin (penguin069)", "Smart Buildings: Hot Loop Full Nov14", "penguin")
add_text(doc, "This notebook inherits a hot-storage controller and adds extra hot-water loop flow. It watches the last action history and estimates delivered coil heat. Additional water is sent only to terminals already at their physical discharge-temperature limit, so the extra circulation is intended to exploit the gap between commanded boiler settings and the simulator’s reservoir accounting.")
add_bullet(doc, "Add flow only to saturated terminals. ", "Calculate the extra flow needed to cover the stored-water temperature gap, then allocate it only where terminal coils are already saturated. Unsaturated terminals are left alone so their heat delivery is preserved.")
add_bullet(doc, "Check the actual submitted action. ", "After quantization/normalization, recompute delivered heat and reject or fall back if it changes beyond a tight tolerance. Track estimated gas saved and extra pump electricity; the code includes a gas-cost ratio threshold before accepting adjustments.")
add_bullet(doc, "Separate energy accounting from physical demand. ", "The notebook itself says the benefit depends on reservoir accounting, not on reducing physical heat demand. Its reported selected variant had no graded leaderboard score in the notebook snapshot.")
add_text(doc, "Caution: this is deterministic control code, but its incentive is tied to a command-based gas-flow billing behavior. It is useful as an example of validating the reward and accounting implementation; it is not a sound rule to carry over if gas cost is charged consistently against actual heat supplied.")

doc.add_heading("6. JuniorParadox, Apex Sovereign V8", level=2)
add_source_line(doc, "JuniorParadox (Mohit Nehete)", "Smart Buildings Apex Sovereign V8", "junior")
add_text(doc, "V8 is the endpoint of a long inherited policy chain. Its notebook attributes lineage to Daniel Wu’s analytical control, jazivxt’s Facilities controller, and Penguin’s hot-storage and smooth-recovery work. The selected class uses deterministic observers, supervisory thresholds, and operating-point grids; the mention of PyTorch in the notebook is not evidence of a trained policy, and the author says no neural weights are used.")
add_bullet(doc, "Keep margin away from the comfort edge. ", "Use a 0.12 K margin and 1.5 recovery steps. The author argues delayed thermal response and arrival fluctuations make boundary riding unreliable, with disproportionate comfort penalties when the band is crossed.")
add_bullet(doc, "Use climate-specific hot-water storage. ", "Charge at 350 K, then lower the commanded setpoint to 310 K while the physical tank still holds hotter water. The notebook specifies a discharge floor of 335 K in mild weather above 7 °C, 339 K below −8 °C, and 338 K otherwise. If any reheat valve exceeds 0.88, recharge to 350 K.")
add_bullet(doc, "Shut off the pump only in deep standby. ", "With no reheat, during unoccupied night/weekend conditions, set pump pressure to zero and the discrete command off. During occupied periods or prewarm, keep it energized at the minimum-head law to avoid delivery delay.")
add_bullet(doc, "Search a finer economizer grid. ", "Evaluate recirculation ratios 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, and 0.65 for outside-air cooling opportunities.")
add_text(doc, "Major limitation: the notebook explicitly describes its 350/310 K sawtooth as exploiting a former mismatch where gas billing followed the commanded setpoint while coils drew heat from the hotter physical tank. That makes it version-specific reward accounting, not a defensible energy-saving rule. Its other ideas—comfort reserve, minimum pump head, conditional pump shutdown, and finer economizer search—are separable from that exploit and should be evaluated independently.")

doc.add_heading("7. Alex Chilton, residual PPO trained on a rule controller", level=2)
add_source_line(doc, "Alex Chilton", "Yes, RL Can Run a Building: Residual PPO", "ppo")
add_text(doc, "This is the clearest genuinely learned policy in the sample, and the author’s key design choice is to train a correction around an already competent hand rule. The base is malyshevdanil’s per-zone PI controller plus an off-hours schedule rule. The network’s last layer starts at zero, so before training it exactly reproduces that base. PPO is then trained from simulated reward to produce bounded action residuals.")
add_bullet(doc, "Use shared, entity-specific networks. ", "One zone network is applied to every zone, one AHU network to every air handler, and one plant network to the hot-water plant. The same weights are intended to transfer across buildings with different numbers of zones and AHUs. Inputs are each entity’s sensors, comfort errors, proposed rule action, and contextual time/weather features; AHU inputs also include summaries of its zones.")
add_bullet(doc, "Let the learner tune continuous controls, while the rule keeps key supervisory authority. ", "The residual can adjust damper and reheat commands, shift zone targets by up to about ±1 K in the zone-target version, and correct AHU supply temperature, static pressure, outside-air share, and hot-water setpoints. In the gated setup, the rule still chooses warm-up timing and most on/off behavior, and handles off-hours. Later experiments gave the learner more hours and more authority; the notebook says access to overnight operation let it learn thermal storage behavior.")
add_bullet(doc, "Train across buildings and climates, then select on unseen scenarios. ", "The reported PPO runs start with five of the six supplied training buildings across five climates, using full 30-day episodes and parallel workers. Building 8 is held out for checkpoint selection in the first stage, then later runs also use hundreds or thousands of generated buildings and a separate held-out evaluation set. Actions are evaluated without exploration noise.")
add_bullet(doc, "Expect learning curves and transfer to be uneven. ", "The author reports non-monotonic progress: more steps sometimes worsened the score, seeds peaked at different times, and one checkpoint had extreme temporary Fairbanks failures hidden by the mean. Giving learned on/off switches to the policy caused it to shut heat off in deep cold; giving it the warm-up start also hurt transfer in some tests. The notebook’s own experiments therefore support checking the worst cold scenario and comparing checkpoints on held-out buildings, not choosing the latest or best-mean checkpoint blindly.")
add_bullet(doc, "Separate genuine savings from reward bugs. ", "The authors estimate about 39% of an early round-one gain came from a simulator bug that billed boiler heat at the commanded setpoint instead of actual tank temperature. They report that most of the improvement remained under an honest rebill and the organisers’ energy-balanced tank fix, then trained later runs using an honest bill. This is a useful example of the learner discovering a loophole even when it was not deliberately programmed.")
add_text(doc, "The notebook also compares its learned residual with public Apex V8 on the same generated-building evaluation in the patched round-two simulator: over 2,016 steps, Apex V8 scored 0.007161 and the residual 0.008147, so Apex was better in that test. A new residual trained on Apex V8 also failed to beat the base in the reported checkpoints. This is a limited 6.1-hour comparison, not a full 30-day match, but it is a concrete warning against assuming that “learned” means stronger than a well-engineered deterministic controller.")

doc.add_heading("What I would take forward", level=1)
add_text(doc, "My synthesis from these notebooks is to begin with the transparent ideas that match the control objective, then test each addition under held-out buildings and climates:")
add_bullet(doc, "Build around comfort timing and thermal lag. ", "Use a conservative comfort margin, a simple response predictor, and preheat only when the predicted recovery time requires it. The Sitraka and Arsen examples make these decisions inspectable.")
add_bullet(doc, "Keep system identification separate from policy training. ", "A bounded online thermal model plus a fixed optimizer or rule set is a reasonable middle ground when you want adaptivity but need decisions that can be explained and replayed.")
add_bullet(doc, "Spend fan and pump power only to meet a real zone request. ", "The strongest repeated operating rule is minimum sufficient pressure/flow, plus explicit AHU or pump shutdown when conditions permit.")
add_bullet(doc, "Use vacancy inference only with a safe fallback. ", "Comfort relaxation can save energy, but only if occupancy evidence is robust. Keep comfort control intact when counts, residuals, or assignments are ambiguous.")
add_bullet(doc, "Do not select a strategy from leaderboard labels alone. ", "Several pages show different scores or grading states across versions, and local suites differ. Compare the same submitted version on the same buildings, weather, episode length, and simulator release; include worst-case cold-climate comfort, not only a mean score.")
add_bullet(doc, "Treat reward-model quirks as a separate investigation. ", "The hot-loop and Apex sawtooth examples expressly rely on older accounting behavior. Validate billed energy against physical heat delivery and current simulator code before adopting any apparent gain.")

doc.add_heading("Coverage and source notes", level=1)
add_text(doc, "The review sampled six deterministic or deterministically adaptive controller notebooks and one learned PPO notebook visible in the competition’s public Code tab on 3 December 2026. The selection emphasizes notebooks with enough public implementation detail to recover the control rules or learning method; it is not an exhaustive inventory or a ranking. All claims above are attributed to the linked notebook descriptions or source code. “Adaptive” denotes updates computed from the policy’s own observation/action history; it does not imply an offline-trained reinforcement-learning policy.")
p = doc.add_paragraph()
p.add_run("Competition Code tab: ")
hyperlink(p, "public notebook listings", SOURCES["competition"])
p.add_run(". The learned PPO profile above covers ")
hyperlink(p, "Yes, RL Can Run a Building: Residual PPO", SOURCES["ppo"])
p.add_run(" by Alex Chilton.")

footer = sec.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.LEFT
footer.add_run("Smart Buildings Code Tab Review")
tab = OxmlElement("w:ptab")
for attribute, value in (("alignment", "right"), ("relativeTo", "margin"), ("leader", "none")):
    tab.set(qn("w:" + attribute), value)
footer.add_run()._r.append(tab)
field = OxmlElement("w:fldSimple")
field.set(qn("w:instr"), "PAGE")
footer._p.append(field)
for run in footer.runs:
    run.font.name = "Times New Roman"
    run.font.size = Pt(9)

doc.core_properties.title = "Smart Buildings Competition: Deterministic Control Rules in the Code Tab"
doc.core_properties.subject = "Attributed review of six public competition controller notebooks"
doc.core_properties.author = "OpenAI"
doc.save(OUT)
print(OUT)
