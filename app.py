import streamlit as st

# --- 1. การตั้งค่าหน้าเว็บ ---
st.set_page_config(
    page_title="Future Sales Forecast",
    page_icon="🏠",
    layout="wide"
)

# --- 2. ส่วนหัวเรื่อง ---
st.markdown(
    "<h1 style='text-align: center; color: #4CAF50;'>Predicting Future Sales using Machine Learning Web Application</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<h3 style='text-align: center; color: #888;'>Machine Learning System Course Project</h3>",
    unsafe_allow_html=True
)
st.markdown("---")

# --- 3. คำอธิบาย ---
st.markdown("""
<div style='font-size:18px; text-align: justify;'>
This web application is developed as part of the <span style='color: #4CAF50; font-weight: bold;'>Machine Learning</span> course to demonstrate the process of applying Machine Learning for sales forecasting.  
<br><br>
Please select the <b>'🔮 Predict'</b> page from the sidebar on the left to start the demonstration.
</div>
""", unsafe_allow_html=True)
st.markdown("---")

st.image("https://i.imgur.com/g1f2s3z.png", caption="Project Workflow (Example)")

st.sidebar.success("Select a page above to begin.")

