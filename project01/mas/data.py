"""Hồ sơ bệnh nhân: lược đồ nhập liệu thân thiện, ánh xạ sang 17 chỉ số BRFSS 2025 và các "vai" bệnh nhân mẫu.

=====================  BẢN ĐỒ FILE (thầy hỏi "hồ sơ bệnh nhân / biểu mẫu nhập / 17 chỉ số ở đâu" thì mở file này)  =====================
Không phải một agent riêng: đây là lớp DỮ LIỆU đầu vào dùng chung cho mọi agent (DL, luật, RL, phản biện, what-if).

Luồng dữ liệu: người dùng nhập biểu mẫu (fields) → normalize() làm sạch/kẹp giá trị → to_vector() đổi thành vector 17 số BRFSS → DLAgent.predict().

Thành phần chính (tìm theo tên):
  - FEATURES   : 17 chỉ số BRFSS 2025 theo ĐÚNG thứ tự cột khi huấn luyện MLP (train/train_dl.py, ánh xạ cột ở train/brfss.py). Đổi thứ tự là mô hình sai.
  - AGE_EDGES  : các mốc tuổi chia 13 nhóm tuổi BRFSS (nhóm 1 = 18–24 … nhóm 13 = 80+).
  - SYMPTOMS   : 6 triệu chứng người dùng có thể chọn (id, nhãn tiếng Việt).
  - DEFAULT    : hồ sơ mặc định (giá trị khi người dùng bỏ trống).
  - PERSONAS   : 5 bệnh nhân mẫu (Lan, Minh, Hùng, An, Hoa) để demo nhanh; "Cô Hoa" cố ý tạo tình huống mô hình và đường huyết bất đồng (kích hoạt Bác sĩ phản biện).
  - fields()   : mô tả biểu mẫu cho giao diện web (nhãn, loại ô nhập, giới hạn, nhóm).
  - normalize(): làm sạch hồ sơ — chỉ giữ khóa hợp lệ, ép kiểu, kẹp khoảng giá trị (tuổi 18–95, cao 130–210, nặng 35–180, ...).
  - bmi(), age_group(), to_vector() : tính BMI = kg/m², đổi tuổi sang nhóm BRFSS, tạo vector 17 số.
Trường chol_check ("đã đo mỡ máu 5 năm qua") KHÔNG phải đầu vào của mô hình (BRFSS 2025 không có câu này); nó chỉ dùng cho luật nhắc tầm soát R9.

Được gọi từ: mas/orchestrator.py (meta, consult), mas/dl_agent.py (normalize, to_vector, FEATURES), mas/rules.py, mas/critic.py,
             mas/whatif.py, server.py (trả fields/PERSONAS cho giao diện qua /api/meta).
===============================================================================================================================
"""
from __future__ import annotations

# 17 chỉ số đầu vào của MLP, ĐÚNG thứ tự cột dùng khi huấn luyện trên BRFSS 2025 (xem train/brfss.py và artifacts/dl_metrics.json).
# So với bộ BRFSS 2015 cũ (21 chỉ số): bỏ CholCheck, Fruits, Veggies, AnyHealthcare, NoDocbcCost (bản 2025 không có các câu này
# trong tệp đã làm sạch), thêm KidneyDisease (bệnh thận, có trong BRFSS 2025).
FEATURES = ["HighBP", "HighChol", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack", "KidneyDisease", "PhysActivity",
            "HvyAlcoholConsump", "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income"]

# Mốc trên của từng nhóm tuổi: tuổi ≤24 → nhóm 1, 25–29 → nhóm 2, ... > 79 → nhóm 13 (xem age_group()).
AGE_EDGES = [24, 29, 34, 39, 44, 49, 54, 59, 64, 69, 74, 79]  # nhóm tuổi BRFSS 1..13
# Triệu chứng người dùng chọn: (id dùng trong code, nhãn hiển thị). rules.py/critic.py coi 4 triệu chứng đầu (khát, tiểu nhiều, sụt cân, nhìn mờ) là "điển hình".
SYMPTOMS = [("thirst", "Khát nước nhiều"), ("frequent_urination", "Đi tiểu nhiều"), ("fatigue", "Mệt mỏi"),
            ("blurred_vision", "Nhìn mờ"), ("slow_healing", "Vết thương lâu lành"), ("weight_loss", "Sụt cân không rõ lý do")]

# Hồ sơ mặc định; normalize() lấy giá trị ở đây cho trường người dùng không nhập. fasting_glucose=None nghĩa là chưa đo.
DEFAULT = dict(name="Bạn", age_years=45, sex="female", height_cm=165, weight_kg=62, high_bp=False, high_chol=False, chol_check=True,
               smoker=False, stroke=False, heart_disease=False, kidney_disease=False, phys_activity=True,
               heavy_alcohol=False, diff_walking=False, gen_health=2, mental_bad_days=2,
               physical_bad_days=2, education=4, income=5, fasting_glucose=None, symptoms=[])

# 5 bệnh nhân mẫu cho demo (nút chọn nhanh trên giao diện). Mỗi persona = DEFAULT ghi đè vài trường.
PERSONAS = [
    dict(id="lan", name="Chị Lan, 34 tuổi", story="Nhân viên văn phòng, năng động, ăn uống cân đối. Đi khám để yên tâm.",
         profile=dict(DEFAULT, name="Chị Lan", age_years=34, sex="female", height_cm=162, weight_kg=54, gen_health=2, fasting_glucose=88)),
    dict(id="minh", name="Anh Minh, 52 tuổi", story="Quản lý hay ngồi họp, thừa cân, huyết áp cao, ít vận động và thích ăn đồ ngọt.",
         profile=dict(DEFAULT, name="Anh Minh", age_years=52, sex="male", height_cm=170, weight_kg=88, high_bp=True, high_chol=True,
                      smoker=True, phys_activity=False, gen_health=4, physical_bad_days=8,
                      fasting_glucose=118, symptoms=["fatigue", "thirst"])),
    dict(id="hung", name="Bác Hùng, 67 tuổi", story="Đã nghỉ hưu, gần đây khát nước, đi tiểu nhiều, sụt cân; đường huyết đo ở nhà khá cao.",
         profile=dict(DEFAULT, name="Bác Hùng", age_years=67, sex="male", height_cm=165, weight_kg=71, high_bp=True, high_chol=True,
                      heart_disease=True, diff_walking=True, phys_activity=False, gen_health=4, physical_bad_days=12, mental_bad_days=5,
                      fasting_glucose=262, symptoms=["thirst", "frequent_urination", "weight_loss", "blurred_vision"])),
    dict(id="an", name="Em An, 24 tuổi", story="Sinh viên hay thức khuya, ăn vặt nhiều nhưng còn trẻ, cân nặng bình thường.",
         profile=dict(DEFAULT, name="Em An", age_years=24, sex="female", height_cm=158, weight_kg=51, phys_activity=False,
                      gen_health=3, mental_bad_days=10, education=3, income=2, fasting_glucose=92)),
    dict(id="hoa", name="Cô Hoa, 41 tuổi", story="Trông khỏe, cân nặng bình thường, ăn uống ổn, nhưng lần xét nghiệm gần đây đường huyết đói lên 190 mg/dL. Mô hình dữ liệu thấy hồ sơ lành mạnh nên hai bên bất đồng.",
         profile=dict(DEFAULT, name="Cô Hoa", age_years=41, sex="female", height_cm=160, weight_kg=54, gen_health=2, fasting_glucose=190)),
]


def fields():
    """Lược đồ biểu mẫu cho giao diện (nhãn tiếng Việt, gợi ý, giới hạn)."""
    num = lambda k, label, lo, hi, d, unit, help_, group: dict(key=k, label=label, type="number", min=lo, max=hi, default=d, unit=unit, help=help_, group=group)
    yes = lambda k, label, d, help_, group: dict(key=k, label=label, type="bool", default=d, help=help_, group=group)
    return [
        dict(key="name", label="Tên", type="text", default="Bạn", help="Tên hiển thị trong phòng khám", group="Thông tin chung"),
        num("age_years", "Tuổi", 18, 95, 45, "tuổi", "Tuổi càng cao nguy cơ càng tăng", "Thông tin chung"),
        dict(key="sex", label="Giới tính", type="select", options=[["female", "Nữ"], ["male", "Nam"]], default="female", help="", group="Thông tin chung"),
        num("height_cm", "Chiều cao", 130, 210, 165, "cm", "Dùng để tính BMI", "Thể trạng"),
        num("weight_kg", "Cân nặng", 35, 180, 62, "kg", "Dùng để tính BMI", "Thể trạng"),
        yes("high_bp", "Huyết áp cao", False, "Bác sĩ từng nói bạn bị cao huyết áp", "Bệnh nền"),
        yes("high_chol", "Mỡ máu cao", False, "Cholesterol máu cao", "Bệnh nền"),
        yes("heart_disease", "Bệnh tim / nhồi máu", False, "Từng bị bệnh mạch vành hoặc nhồi máu cơ tim", "Bệnh nền"),
        yes("stroke", "Từng đột quỵ", False, "", "Bệnh nền"),
        yes("kidney_disease", "Bệnh thận", False, "Bác sĩ từng nói bạn bị bệnh thận (không tính sỏi thận, nhiễm trùng)", "Bệnh nền"),
        yes("diff_walking", "Đi lại khó khăn", False, "Khó đi bộ hoặc leo cầu thang", "Bệnh nền"),
        yes("smoker", "Hút thuốc", False, "Đã hút từ 100 điếu trở lên trong đời", "Lối sống"),
        yes("heavy_alcohol", "Uống nhiều rượu bia", False, "Nam trên 14 ly, nữ trên 7 ly mỗi tuần", "Lối sống"),
        yes("phys_activity", "Có vận động", True, "Có tập thể dục trong 30 ngày qua", "Lối sống"),
        dict(key="gen_health", label="Tự đánh giá sức khỏe", type="select", default=2, group="Cảm nhận sức khỏe", help="",
             options=[[1, "Rất tốt"], [2, "Tốt"], [3, "Khá"], [4, "Kém"], [5, "Rất kém"]]),
        num("mental_bad_days", "Ngày tinh thần kém", 0, 30, 2, "ngày/tháng", "Số ngày căng thẳng hoặc buồn trong 30 ngày", "Cảm nhận sức khỏe"),
        num("physical_bad_days", "Ngày thể chất kém", 0, 30, 2, "ngày/tháng", "Số ngày đau ốm hoặc chấn thương trong 30 ngày", "Cảm nhận sức khỏe"),
        yes("chol_check", "Đã đo mỡ máu 5 năm qua", True, "Chỉ dùng cho luật nhắc tầm soát, không phải đầu vào của mô hình", "Khám chữa bệnh"),
        dict(key="education", label="Học vấn", type="select", default=4, group="Khác", help="",
             options=[[1, "Chưa tốt nghiệp THPT"], [2, "Tốt nghiệp THPT"], [3, "Đang/đã học cao đẳng, đại học"], [4, "Tốt nghiệp cao đẳng/đại học"]]),
        dict(key="income", label="Thu nhập hộ gia đình (USD/năm, theo thang BRFSS)", type="select", default=5, group="Khác", help="",
             options=[[1, "Dưới 15 nghìn"], [2, "15–25 nghìn"], [3, "25–35 nghìn"], [4, "35–50 nghìn"], [5, "50–100 nghìn"], [6, "100–200 nghìn"], [7, "Từ 200 nghìn"]]),
        num("fasting_glucose", "Đường huyết đói (nếu biết)", 50, 500, None, "mg/dL", "Để trống nếu chưa đo; dùng cho luật an toàn", "Xét nghiệm"),
        dict(key="symptoms", label="Triệu chứng gần đây", type="multi", options=SYMPTOMS, default=[], help="Chọn các triệu chứng bạn đang có", group="Xét nghiệm"),
    ]


def normalize(profile: dict) -> dict:
    """Làm sạch hồ sơ từ giao diện/API: bắt đầu từ DEFAULT, chỉ nhận khóa có trong DEFAULT, ép kiểu và kẹp khoảng hợp lệ
    (tuổi 18–95, cao 130–210 cm, nặng 35–180 kg, đường huyết 40–500, số ngày xấu 0–30), lọc triệu chứng lạ. Luôn trả dict đầy đủ khóa."""
    p = dict(DEFAULT)
    for k, v in (profile or {}).items():
        if k in DEFAULT:
            p[k] = v
    p["age_years"] = int(min(95, max(18, float(p["age_years"]))))
    p["height_cm"] = float(min(210, max(130, float(p["height_cm"]))))
    p["weight_kg"] = float(min(180, max(35, float(p["weight_kg"]))))
    if p["fasting_glucose"] in ("", None):
        p["fasting_glucose"] = None
    else:
        p["fasting_glucose"] = float(min(500, max(40, float(p["fasting_glucose"]))))
    p["symptoms"] = [s for s in (p.get("symptoms") or []) if s in dict(SYMPTOMS)]
    p["sex"] = "male" if p["sex"] == "male" else "female"
    for k, hi in (("gen_health", 5), ("education", 4), ("income", 7)):
        p[k] = int(min(hi, max(1, int(p[k]))))
    for k in ("mental_bad_days", "physical_bad_days"):
        p[k] = int(min(30, max(0, float(p[k]))))
    return p


def bmi(p: dict) -> float:
    """BMI = cân nặng (kg) / chiều cao (m)²."""
    return p["weight_kg"] / (p["height_cm"] / 100.0) ** 2


def age_group(age: float) -> int:
    """Đổi tuổi (năm) sang nhóm tuổi BRFSS 1..13 bằng cách đếm số mốc AGE_EDGES mà tuổi vượt qua."""
    return 1 + sum(age > e for e in AGE_EDGES)


def to_vector(p: dict) -> list[float]:
    """Hồ sơ thân thiện -> vector 17 chỉ số BRFSS 2025 đúng thứ tự FEATURES (cùng cách mã hóa với train/brfss.py)."""
    b = lambda k: 1.0 if p[k] else 0.0
    return [b("high_bp"), b("high_chol"), round(bmi(p), 1), b("smoker"), b("stroke"), b("heart_disease"), b("kidney_disease"),
            b("phys_activity"), b("heavy_alcohol"), float(p["gen_health"]), float(p["mental_bad_days"]), float(p["physical_bad_days"]),
            b("diff_walking"), 1.0 if p["sex"] == "male" else 0.0, float(age_group(p["age_years"])), float(p["education"]), float(p["income"])]
