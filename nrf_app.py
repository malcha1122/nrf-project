
import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer, util
import time
import requests
from streamlit_lottie import st_lottie

# 1. 페이지 설정
st.set_page_config(page_title="NRF 연구지원 AI 헬퍼", layout="centered")

# --- [안전한 애니메이션 로드 함수] ---
def load_lottieurl(url: str):
    try:
        r = requests.get(url, timeout=5)
        if r.status_code != 200: return None
        return r.json()
    except Exception:
        return None

# 춤추는 캐릭터 애니메이션 (검증된 안정적인 주소)
lottie_dancing = load_lottieurl("https://lottie.host/8550186c-2041-477d-8628-87401319c5c2/v92r9f4rA5.json")

# --- [모델 및 데이터 준비] ---
@st.cache_resource
def load_model():
    return SentenceTransformer('jhgan/ko-sroberta-multitask')

def get_sample_data():
    data = [
        {"title": "AI 기반 초미세먼지 예측 모델", "abstract": "딥러닝 알고리즘을 활용하여 미세먼지 농도를 실시간 예측합니다.", "category": "정보통신", "keywords": "AI, 미세먼지"},
        {"title": "스마트 팜 자동 제어 시스템", "abstract": "IoT 센서 데이터를 통해 농작물 환경을 자동 조절합니다.", "category": "농림수산", "keywords": "스마트팜, IoT"},
        {"title": "차세대 배터리 효율 연구", "abstract": "나노 소재를 활용해 배터리 성능을 개선합니다.", "category": "에너지/자원", "keywords": "배터리, 나노소재"}
    ]
    return pd.DataFrame(data)

# 페이지 관리 시스템
if 'page' not in st.session_state:
    st.session_state.page = 'HOME'

def nav(page_name):
    st.session_state.page = page_name

model = load_model()
df = get_sample_data()

# --- [페이지 1: HOME] ---
if st.session_state.page == 'HOME':
    st.title("🎓 NRF 연구지원 AI 진단 서비스")
    st.write("---")
    st.markdown("### 👋 본 서비스는 NRF 과제 선정을 돕는 AI 도구입니다.")
    st.info("연구자들이 계획서를 제출하기 전, AI가 유사도와 키워드를 미리 분석해 드립니다.")
    if st.button("연구 논문 초록 작성하러 가기 👉", use_container_width=True):
        nav('INPUT')
        st.rerun()

# --- [페이지 2: INPUT] ---
elif st.session_state.page == 'INPUT':
    st.title("📝 연구 초록 작성")
    user_abstract = st.text_area("연구 초록 (Abstract) 입력", placeholder="내용을 상세히 입력해 주세요.", height=300)
    if st.button("🚀 AI 정밀 진단 시작", use_container_width=True):
        if user_abstract:
            st.session_state.temp_input = user_abstract
            nav('LOADING')
            st.rerun()
        else:
            st.error("내용을 입력해 주세요.")

# --- [페이지 3: LOADING (춤추는 캐릭터)] ---
elif st.session_state.page == 'LOADING':
    st.markdown("<h2 style='text-align: center;'>AI 캐릭터가 분석 중입니다!</h2>", unsafe_allow_html=True)
    if lottie_dancing is not None:
        st_lottie(lottie_dancing, height=300, key="loader")
    else:
        st.spinner("분석 중...")

    # 실제 분석 수행
    user_emb = model.encode(st.session_state.temp_input)
    ref_embs = model.encode(df['abstract'].tolist())
    st.session_state.scores = util.pytorch_cos_sim(user_emb, ref_embs)[0]
    time.sleep(2.5) # 캐릭터 춤추는 효과 시간
    nav('RESULT')
    st.rerun()

# --- [페이지 4: RESULT] ---
elif st.session_state.page == 'RESULT':
    st.title("📊 통합 진단 결과 보고서")
    df['similarity'] = st.session_state.scores.tolist()
    top = df.sort_values(by='similarity', ascending=False).iloc[0]
    st.success(f"최고 유사 과제와의 유사도: **{top['similarity']*100:.1f}%**")
    st.info(f"추천 분류: **{top['category']}** | 추천 키워드: **{top['keywords']}**")

    st.write("---")
    if st.button("📧 전문가에게 상세 문의하기 (새 페이지)", use_container_width=True):
        nav('CONTACT')
        st.rerun()
    if st.button("🏠 처음으로"):
        nav('HOME')
        st.rerun()

# --- [페이지 5: CONTACT (상세 문의 폼)] ---
elif st.session_state.page == 'CONTACT':
    st.title("📧 전문가 1:1 상세 문의")
    with st.form("contact_form"):
        st.text_input("수신자", "consult@nrf.go.kr", disabled=True)
        u_mail = st.text_input("회신받을 이메일 주소")
        u_subject = st.text_input("문의 제목", value="[NRF AI 진단] 추가 상담 요청")
        u_content = st.text_area("문의 내용 입력", height=200)
        if st.form_submit_button("문의 내용 전송하기"):
            if u_mail and u_content:
                st.balloons()
                st.success("담당자에게 성공적으로 전송되었습니다! (시뮬레이션)")
            else: st.error("이메일과 내용을 모두 입력해 주세요.")
    if st.button("⬅️ 결과 페이지로 돌아가기"):
        nav('RESULT')
        st.rerun()
