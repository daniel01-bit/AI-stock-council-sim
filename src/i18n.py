"""Bilingual EN / TH UI strings for AI-council-sim (length-matched to prevent layout overflow)."""

from __future__ import annotations

# key -> (English, Thai) — Thai strings are kept concise & length-matched to English
_STRINGS: dict[str, tuple[str, str]] = {
    # Sidebar brand & top toggles
    "brand_sub": ("Stock debate & consensus desk", "โต๊ะดีเบตและฉันทามติหุ้น"),
    "dark_mode": ("Dark Mode", "โหมดมืด"),
    "thai_mode": ("ไทย", "ไทย"),
    # Sidebar groups & controls
    "sec_stock": ("Stock", "หุ้น"),
    "quick_pick_exp": ("Quick Pick & Hot 7D", "เลือกด่วน & หุ้นแรง 7 วัน"),
    "tab_quick_pick": ("Quick Pick", "เลือกด่วน"),
    "tab_hot_7d": ("Hot 7D", "แรง 7 วัน"),
    "all_groups": ("All Groups", "ทุกหมวดหุ้น"),
    "scan_7d_btn": ("Scan 7D Movers", "สแกนหุ้นเหวี่ยง 7 วัน"),
    "scanning_7d": ("Scanning 7D movers...", "กำลังสแกนหุ้น 7 วัน..."),
    "tap_scan_hint": ("Tap Scan to rank biggest 7-day movers.", "กดสแกนเพื่อจัดอันดับหุ้นเหวี่ยงแรง 7 วัน"),
    "debate_rounds": ("Debate Rounds", "จำนวนรอบดีเบต"),
    "sec_ai_model": ("AI Model", "โมเดล AI"),
    "custom_model_id": ("Custom Model ID", "ระบุรหัสโมเดลเอง"),
    "sec_lab_judges": ("Run Mode & Judges", "โหมดรัน & กรรมการ"),
    "mode_live_signal": ("Live Signal (Fast · Profit Path)", "Live Signal (เร็ว · โหมดทำกำไร)"),
    "mode_research_lab": ("Research Lab (4 Branches + 3 Judges)", "Research Lab (4 สาขา + 3 กรรมการ)"),
    "run_lab_toggle": ("Run Lab & 3 Meta-Judges", "รันแล็บ & กรรมการ 3 ตัว"),
    "meta_judge_models": ("Meta-Judge Models", "โมเดลกรรมการ 3 ตัว"),
    "run_sim": ("Run Simulation", "เริ่มจำลอง"),
    "preview_layout": ("Preview Layout", "ดูตัวอย่างหน้าจอ"),
    "sec_forward": ("Forward Check", "ตรวจผลล่วงหน้า"),
    "check_returns": ("Check Returns (1D / 5D / 10D)", "เช็กผลตอบแทน (1D / 5D / 10D)"),
    "checking_returns": ("Checking realized returns vs SPY...", "กำลังตรวจผลตอบแทนจริงเทียบ SPY..."),
    "sec_history": ("History", "ประวัติการรัน"),
    "no_runs_yet": ("No runs yet.", "ยังไม่มีประวัติการรัน"),
    # Landing page
    "hero_sub": (
        "Five investor personas read the same news, vote blind, debate live, and let three judges score the final call.",
        "นักลงทุน 5 สไตล์อ่านข่าวชุดเดียวกัน โหวตลับ ดีเบตสด และให้กรรมการ 3 ตัวตัดสินคำตอบสุดท้าย",
    ),
    "chip_news_only": ("News + 7D Price Only", "ใช้เฉพาะข่าว + ราคา 7 วัน"),
    "chip_no_ta": ("No Technical Indicators", "ไม่ใช้อินดิเคเตอร์เทคนิค"),
    "step_01_t": ("Market Brief", "สรุปข่าวตลาด"),
    "step_01_d": (
        "Pulls recent headlines and 7-day price change into one clean summary.",
        "คัดกรองข่าวล่าสุดและราคา 7 วันเป็นสรุปข้อเท็จจริงชุดเดียว",
    ),
    "step_02_t": ("Council Debate", "วงดีเบตสภา"),
    "step_02_d": (
        "Five personas vote blind, debate across rounds, and cast final ballots.",
        "5 คาแรคเตอร์โหวตลับ ดีเบตข้ามรอบ และโหวตชี้ขาดพร้อมกัน",
    ),
    "step_03_t": ("Experiment Lab", "แล็บทดลอง"),
    "step_03_d": (
        "Compares single, isolated, council, and full-herd setups side by side.",
        "เทียบ 4 โหมดทดลอง (เดี่ยว, แยกโหวต, ปิดชื่อ, เปิดหมด) คู่ขนาน",
    ),
    "step_04_t": ("Meta-Judges", "คณะกรรมการ"),
    "step_04_d": (
        "Three independent judges review the session and track 5-day accuracy.",
        "กรรมการอิสระ 3 โมเดลโหวตแบบปิดชื่อและเก็บสถิติความแม่น 5 วัน",
    ),
    "open_preview": ("Open Preview", "เปิดหน้าตัวอย่าง"),
    # God View KPI & Sections
    "kpi_7d_price": ("7D Price", "ราคา 7 วัน"),
    "kpi_final_vote": ("Final Vote", "โหวตสุดท้าย"),
    "kpi_after_debate": ("After debate", "หลังดีเบต"),
    "kpi_initial_vote": ("Initial Vote", "โหวตแรก"),
    "kpi_before_debate": ("Before debate", "ก่อนดีเบต"),
    "kpi_changed": ("Changed Minds", "เปลี่ยนโหวต"),
    "kpi_switched": ("Switched stance", "สลับข้าง"),
    "kpi_herding": ("Herding", "การแห่ตาม"),
    "kpi_polarization": ("Polarization", "ความสุดโต่ง"),
    "kpi_disagreement": ("Disagreement", "เสียงแตก"),
    "kpi_avg_5d_up": ("Avg 5D Up", "โอกาสขึ้น 5 วัน"),
    "kpi_avg_pos": ("Avg Position", "สัดส่วนเฉลี่ย"),
    "sec_market_brief": ("Market Brief", "สรุปข่าวและข้อเท็จจริง"),
    "key_facts": ("Key Facts", "ข้อเท็จจริงหลัก"),
    "catalysts": ("Catalysts", "ปัจจัยบวก"),
    "risks": ("Risks", "ความเสี่ยง"),
    "news_sources": ("News Sources", "แหล่งข่าวอ้างอิง"),
    "sec_initial_votes": ("Initial Votes", "โหวตลับรอบแรก"),
    "shared_tally_title": (
        "Shared vote count before debate (names hidden)",
        "ยอดโหวตรวมก่อนดีเบต (ซ่อนชื่อและเหตุผล)",
    ),
    "sec_debate": ("Council Debate", "วงดีเบตสภา"),
    "tab_all": ("All", "ทั้งหมด"),
    "round_prefix": ("Round", "รอบที่"),
    "sec_final_verdict": ("Final Verdict", "คำตัดสินสุดท้าย"),
    "vote_changes": ("Vote Changes", "ตารางการเปลี่ยนโหวต"),
    "sec_exp_lab": ("Experiment Lab", "แล็บทดลองคู่ขนาน"),
    "exp_lab_cap": (
        "Same news brief tested across four decision setups.",
        "ทดสอบข่าวชุดเดียวกันบน 4 รูปแบบการตัดสินใจ",
    ),
    "sec_meta_judges": ("Meta-Judges", "คณะกรรมการ 3 โมเดล"),
    "meta_judges_cap": (
        "Three independent judges review the council debate and pick the strongest call.",
        "กรรมการอิสระ 3 ตัวประเมินวงดีเบตและโหวตเลือกผู้ตัดสินแบบปิดชื่อ",
    ),
    "selected_winner": ("Selected Winner", "ผู้ตัดสินที่ได้รับเลือก"),
    "sec_strategy": (
        "Standalone Strategy Ticket (T+5D Behavioral Mispricing)",
        "ใบสัญญาณกลยุทธ์ Standalone (ถือ T+5D)",
    ),
    "gate_audit": ("Deterministic Strategy Gate Audit", "ผลตรวจ 4 ด่านกลยุทธ์เชิงระบบ"),
    "sec_portfolio": (
        "Standalone Paper Portfolio Ledger (T+5D vs SPY)",
        "พอร์ตจำลอง Standalone (T+5D เทียบ SPY)",
    ),
    "sec_scoreboard": ("Judge Scoreboard", "ตารางคะแนนกรรมการ"),
    # Strategy & Portfolio KPI labels
    "st_action": ("Action", "คำสั่ง"),
    "st_alloc": ("Allocation", "สัดส่วนไม้"),
    "st_prob": ("Effective P(Up 5D)", "โอกาสขึ้น 5 วัน"),
    "st_ensemble": ("De-Biased Ensemble", "ค่าเฉลี่ยลด Bias"),
    "pf_actionable": ("Actionable / Total", "เข้าเทรด / ทั้งหมด"),
    "pf_abstained": ("Abstained (NO TRADE)", "งดเข้า (NO TRADE)"),
    "pf_settled": ("Settled (T+5D)", "ปิดผลแล้ว (T+5D)"),
    "pf_wr_pf": ("Win Rate / PF", "อัตราชนะ / PF"),
    "pf_ret_dd": ("Cum Return / MaxDD", "ผลตอบแทนรวม / DD"),
    # Live Outcome Tracker (Path 1)
    "sec_live_tracker": ("Live Outcome Tracker (Run Date → Latest)", "ติดตามผลราคาจริง (วันรัน → วันล่าสุด)"),
    "track_toggle": ("Track Live Price vs Run Date", "ดึงราคาล่าสุดมาเทียบวันรัน"),
    "refresh_price_btn": ("Refresh Price", "อัปเดตราคา"),
    "trk_entry_latest": ("Entry → Latest", "ราคาวันรัน → ล่าสุด"),
    "trk_price_chg": ("Price Change %", "ราคาเปลี่ยนแปลง"),
    "trk_council_pnl": ("Council Profit %", "กำไรจำลอง (สภา)"),
    "trk_strat_pnl": ("Strategy Profit %", "กำไรพอร์ต (กลยุทธ์)"),
    "trk_vs_spy": ("Excess vs SPY", "เทียบ SPY"),
    "trk_mfe_mae": ("H/L", "สูง/ต่ำ"),
    "trk_from": ("Entry", "วันรัน"),
    "trk_pending_close": ("Pending close", "รอตลาดปิด"),
    "trk_who_right": ("Who Was Right Today? (Simulated Profit)", "ใครทายถูก ณ วันนี้? (กำไรจำลองรายตัว)"),
    "trk_no_new_days": (
        "No new trading sessions closed after the run date yet (0 trading days elapsed).",
        "ยังไม่มีวันทำการตลาดปิดเพิ่มหลังวันรัน (ผ่านมา 0 วันทำการ)",
    ),
}


def tr(key: str, thai: bool = False) -> str:
    """Return localized string for `key` (EN when thai=False, TH when thai=True)."""
    pair = _STRINGS.get(key)
    if pair is None:
        return key
    return pair[1] if thai else pair[0]
