# AI-stock-council-sim (Stock Council Simulator)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ai-stock-council-sim.streamlit.app/)

**ภาษา:** [English](README.md) | **ภาษาไทย**

**การจำลองแบบ multi-agent ด้วย LLM** เชิงทดลอง: ให้ AI 5 ตัวที่สวมบทนักลงทุนต่างนิสัยอ่านข่าวล่าสุด + % ราคาเปลี่ยน 7 วันของหุ้นตัวเดียวกัน โหวต → ถกเถียงภายใต้ข้อมูลจำกัด → โหวตใหม่ โปรเจกต์นี้วัด **พฤติกรรมของ agent** (เปลี่ยนใจ, ตามกัน, แบ่งขั้ว) **ยังไม่มีหลักฐานว่าทำนายราคาหุ้นได้**

ใช้ Python, `google-genai` (Pydantic structured output), รองรับ OpenAI / Anthropic / Ollama, `yfinance`, `asyncio`, Streamlit และ `pytest`

---

## สถานะจริง (อ่านก่อน)

| ด้าน | สถานะ |
| :--- | :--- |
| ผู้เขียนโค้ด | AI coding assistant เขียนเกือบทั้งหมด ผู้จัดทำออกแบบการทดลอง ข้อจำกัด UX และรัน/ตรวจผลจริง |
| ขนาด | ~10,700 บรรทัด (`app.py` ไฟล์เดียว ~3,000 บรรทัด ยังไม่ refactor) |
| เทสต์ | 29 tests ใช้ **LLM จำลอง (mock)** ผ่านทั้งหมด ตรวจ logic ของ pipeline ไม่ได้วัดความแม่นในการทำนาย |
| เดโม | Streamlit Cloud (ลิงก์ด้านบน) ต้องใส่ Gemini API key เอง หรือใช้โหมด Preview |
| หลักฐานการทำนาย | **ยังไม่มี** มี 6 session ในเครื่อง ประเมินผลไปข้างหน้าแล้ว 0 รายการ ต้องมี n ≥ 30–60 ก่อนจึงรายงานได้ |

---

## ระบบทำอะไรบ้าง

1. **Stage 0 — จัดอันดับข่าว + Researcher:** `src/news_ranker.py` แบ่งข่าวเป็น Tier 1–4 ด้วยรายชื่อสำนักข่าวที่เขียนเอง + กฎจับพาดหัว clickbait (Reuters/SEC = T1, CNBC = T2, Motley Fool = T3, พาดหัวแนว listicle = T4 ตัดทิ้ง) ลดน้ำหนักข่าวเก่า และคำนวณคะแนนคุณภาพหลักฐาน 0–100 จากนั้น LLM สรุปเป็น `FactBriefing` (ทั้งสองขั้นใช้กฎ/prompt ไม่ใช่โมเดลที่เทรนเอง)
2. **Stage 1 — โหวตแบบปิดตา:** 5 บุคลิก (Retail FOMO, Fundamentalist, Paranoid Bear, Contrarian, Macro Analyst) โหวตพร้อมกันด้วย `asyncio.gather`
3. **Stage 2 — ถกเถียงแบบข้อมูลจำกัด:** แต่ละตัวเห็นแค่ briefing, ผลโหวตรวมแบบไม่ระบุชื่อ, โหวตเดิมของตัวเอง และบทสนทนาก่อนหน้า (มี unit test ตรวจ)
4. **Stage 3 — โหวตลับรอบสุดท้าย + วัดพฤติกรรม:** opinion shift, herding, polarization, entropy
5. **Counterfactual branches (เลือกได้):** รัน briefing เดียวกันใน 4 รูปแบบเพื่อเทียบผล
6. **Meta-judges:** LLM 3 ตัวต่างโมเดลให้คะแนน branch แล้วสรุป
7. **Forward evaluator:** หลัง T+1/5/10 วันทำการ เทียบคำตัดสินกับผลตอบแทนจริงเทียบ SPY โดยใช้เฉพาะราคาหลังวันที่รัน

```mermaid
flowchart TD
    YF["yfinance: ข่าว + % เปลี่ยน 7 วัน"] --> S0["Stage 0: Researcher -> FactBriefing"]
    S0 --> S1["Stage 1: 5 agents โหวตปิดตา"]
    S1 --> FW{"Prompt firewall: ส่งเฉพาะผลรวมไม่ระบุชื่อ"}
    FW --> S2["Stage 2: ถกเถียง"]
    S2 --> S3["Stage 3: โหวตสุดท้าย + telemetry"]
    S0 -.-> LAB["Counterfactual A-D"]
    S3 --> LAB
    LAB --> MJ["3 meta-judges"]
    MJ --> STORE["data/history/*.json"]
    STORE --> EVAL["Forward evaluator เทียบ SPY"]
    STORE --> UI["Streamlit dashboard"]
```

### ภาพหน้าจอ
![God View Overview](docs/screenshots/god_view_overview.png)
![Counterfactual Lab and Meta-Judges](docs/screenshots/counterfactual_lab_meta_judges.png)

---

## ส่วนที่ยังเป็นการทดลอง / ยังไม่เสร็จ

- **`scripts/batch_run.py` (Path A):** เก็บ session รายวันเพื่อประเมินผล ยังรันไม่นานพอให้มีผล
- **`src/historical_dataset.py` + `scripts/train_calibrator.py` (Path B):** สร้าง dataset จากข่าว SEC 8-K แบบปิดชื่อ + calibrator เล็กๆ ยังไม่ได้รันในขนาดที่สรุปผลได้
- **Unsloth export:** แค่ส่งออกไฟล์ ChatML **ยังไม่ได้ fine-tune โมเดลใดๆ**
- **`src/strategy.py` / `src/paper_portfolio.py`:** กติกาเทรดจำลอง + บัญชี มีด่านคุณภาพหลักฐาน (ไม่เทรดถ้าคะแนน < 35 และไม่มีข่าว Tier 1) โดยรายชื่อ tier และเกณฑ์ 35 ตั้งเอง ไม่ได้จูนจากข้อมูล ยังไม่มีประวัติเทรดจำลอง
- **โหมดรัน 2 แบบ:** `Research Lab` (ครบทุก branch + 3 judges) หรือ `Live Signal` (ข้ามส่วนทดลองเพื่อให้เร็วและถูกกว่า)

---

## วิธีรัน

```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env      # ใส่ GEMINI_API_KEY
python -m streamlit run app.py   # หรือ run_dashboard.bat
python -m pytest -q              # 29 tests ไม่ต้องใช้ API key
```

---

## บทบาทของคน vs AI

| คน (ผู้จัดทำ) | AI coding assistant |
| :--- | :--- |
| ตั้งคำถามวิจัย (โครงสร้างการถกเถียงเปลี่ยนพฤติกรรม LLM ไหม), กำหนดข้อจำกัด "ข่าว + 7 วันเท่านั้น", ออกแบบ stage, ไอเดีย counterfactual และกติกาการประเมินผลไปข้างหน้า | เขียนโค้ดเกือบทั้งหมด: schema, prompt, orchestrator, client, evaluator, UI, tests |
| รันจริง ตรวจผลและ UI ตัดสินใจตัด/เก็บฟีเจอร์ ตรวจว่าไม่มี key หลุดก่อนเปิด public | วิเคราะห์และแก้ error (timeout, 429/503, yfinance ช้า) |

---

## แนวทางพัฒนาต่อ

1. **เก็บหลักฐาน:** รัน `batch_run.py` จนได้ ≥ 60 session ที่ประเมินแล้ว รายงาน hit rate / Brier **พร้อมช่วงความเชื่อมั่น** เทียบ baseline ง่ายๆ (เช่น ทายขึ้นตลอด หรือ agent ตัวเดียว)
2. **ตอบคำถามวิจัยด้วยข้อมูล:** branch ที่มีการถกเถียงต่างจาก agent ตัวเดียวจริงไหม รายงานแม้ผลจะเป็น "ไม่ต่าง"
3. **Refactor `app.py`** เป็นหลายหน้า แยก orchestrator ออกจาก UI
4. **รายงานต้นทุน/ความเร็ว:** token และเวลาต่อ session
5. **เขียนอธิบายด้วยภาษาตัวเอง:** สูตร telemetry และ prompt firewall ใน `docs/`
