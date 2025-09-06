from dotenv import load_dotenv

load_dotenv()
import base64
import streamlit as st
import os
import io
import re
import numpy as np
import pandas as pd
from PIL import Image 
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
import PyPDF2
import docx
import time

# Set page config first
st.set_page_config(
    page_title="ResumeMatcher Pro | AI-Powered ATS", 
    page_icon="📋", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    /* Main styles */
    .main {
        background-color: #f8f9fa;
    }
    
    /* Sidebar styles */
    .css-1d391kg {
        background-color: #1a237e;
    }
    
    .sidebar .sidebar-content {
        background-color: #1a237e;
        color: white;
    }
    
    /* Header styles */
    .header {
        background: linear-gradient(135deg, #1a237e 0%, #3949ab 100%);
        color: white;
        padding: 2rem;
        border-radius: 0.5rem;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .header h1 {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .header p {
        font-size: 1.2rem;
        opacity: 0.9;
    }
    
    /* Card styles */
    .card {
        background-color: white;
        padding: 1.5rem;
        border-radius: 0.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1.5rem;
        border-left: 4px solid #3949ab;
    }
    
    .card h3 {
        color: #1a237e;
        margin-top: 0;
    }
    
    /* Button styles */
    .stButton button {
        background-color: #3949ab;
        color: white;
        border: none;
        padding: 0.7rem 1.5rem;
        border-radius: 0.3rem;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton button:hover {
        background-color: #1a237e;
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
    }
    
    /* Progress bar */
    .stProgress > div > div > div {
        background-color: #3949ab;
    }
    
    /* Metric boxes */
    .metric-box {
        background: linear-gradient(135deg, #3949ab 0%, #1a237e 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 0.5rem;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }
    
    .metric-label {
        font-size: 1rem;
        opacity: 0.9;
    }
    
    /* Keyword chips */
    .keyword-chip {
        display: inline-block;
        background-color: #e8eaf6;
        color: #3949ab;
        padding: 0.3rem 0.8rem;
        border-radius: 1rem;
        margin: 0.3rem;
        font-size: 0.9rem;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    
    /* Section divider */
    .section-divider {
        height: 3px;
        background: linear-gradient(90deg, #1a237e 0%, #3949ab 100%);
        margin: 2rem 0;
        border-radius: 3px;
    }
    
    /* Success message */
    .success-msg {
        background-color: #e8f5e9;
        color: #2e7d32;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2e7d32;
        margin-bottom: 1rem;
    }
    
    /* Warning message */
    .warning-msg {
        background-color: #fff8e1;
        color: #f57c00;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #f57c00;
        margin-bottom: 1rem;
    }
    
    /* Error message */
    .error-msg {
        background-color: #ffebee;
        color: #c62828;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #c62828;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Download required NLTK data with error handling
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    try:
        nltk.download('punkt', quiet=True)
    except Exception as e:
        st.error(f"Error downloading punkt: {str(e)}")

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    try:
        nltk.download('stopwords', quiet=True)
    except Exception as e:
        st.error(f"Error downloading stopwords: {str(e)}")

# Use a simple tokenizer as fallback if NLTK punkt fails
def simple_tokenizer(text):
    return re.findall(r'\b\w+\b', text.lower())

# Get stopwords with fallback
try:
    from nltk.corpus import stopwords
    stop_words = set(stopwords.words('english'))
except:
    # Basic English stopwords as fallback
    stop_words = {'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours', 
                 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her', 'hers', 'herself', 
                 'it', 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 
                 'who', 'whom', 'this', 'that', 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 
                 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 
                 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 
                 'with', 'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after', 'above', 
                 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 
                 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 
                 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 
                 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', 'should', 'now'}

# Header section
col1, col2 = st.columns([3, 1])
with col1:
    st.markdown("""
    <div class="header">
        <h1>ResumeMatcher Pro</h1>
        <p>AI-Powered ATS Resume Tracking System</p>
    </div>
    """, unsafe_allow_html=True)
with col2:
    st.image("https://cdn-icons-png.flaticon.com/512/3209/3209095.png", width=100)

st.markdown("""
<div class="card">
    <h3>🚀 Welcome to ResumeMatcher Pro</h3>
    <p>Upload your resume and a job description to get an instant analysis of how well your resume matches the job requirements. 
    Our AI-powered system will provide you with a match score, missing keywords, and personalized recommendations to improve your resume.</p>
</div>
""", unsafe_allow_html=True)

# Function to extract text from PDF
def extract_text_from_pdf(uploaded_file):
    try:
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {str(e)}")
        return ""

# Function to extract text from DOCX
def extract_text_from_docx(uploaded_file):
    try:
        doc = docx.Document(io.BytesIO(uploaded_file.read()))
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text
    except Exception as e:
        st.error(f"Error reading DOCX: {str(e)}")
        return ""

# Function to preprocess text
def preprocess_text(text):
    # Convert to lowercase
    text = text.lower()
    # Remove special characters and digits but keep words
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    # Tokenize with fallback
    try:
        tokens = nltk.word_tokenize(text)
    except:
        tokens = simple_tokenizer(text)
    # Remove stopwords
    tokens = [token for token in tokens if token not in stop_words and len(token) > 2]
    return " ".join(tokens)

# Function to calculate similarity
def calculate_similarity(job_desc, resume_text):
    # Preprocess texts
    job_desc_clean = preprocess_text(job_desc)
    resume_clean = preprocess_text(resume_text)
    
    # Create TF-IDF vectors
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([job_desc_clean, resume_clean])
    
    # Calculate cosine similarity
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    
    return similarity, vectorizer.get_feature_names_out()

# Function to extract keywords
def extract_keywords(text, top_n=20):
    # Preprocess text
    clean_text = preprocess_text(text)
    
    # Tokenize with fallback
    try:
        tokens = nltk.word_tokenize(clean_text)
    except:
        tokens = simple_tokenizer(clean_text)
    
    # Calculate frequency
    from collections import Counter
    freq_dist = Counter(tokens)
    
    # Get top keywords
    keywords = [word for word, freq in freq_dist.most_common(top_n)]
    
    return keywords

# Function to find missing keywords
def find_missing_keywords(job_desc, resume_text, top_n=15):
    job_keywords = extract_keywords(job_desc, top_n=top_n*2)
    resume_keywords = extract_keywords(resume_text, top_n=top_n*3)
    
    # Find keywords in job description that are missing from resume
    missing_keywords = [keyword for keyword in job_keywords if keyword not in resume_keywords]
    
    return missing_keywords[:top_n]

# Function to generate analysis report
def generate_analysis_report(job_desc, resume_text, similarity_score, missing_keywords):
    report = f"""
# 📊 Resume Analysis Report
    
## Overall Match Score: {similarity_score*100:.2f}%
    
### ✅ Strengths:
"""
    
    # Extract skills and technologies
    skills_pattern = r'\b(python|java|javascript|sql|html|css|react|node\.js|aws|docker|kubernetes|machine learning|ai|data analysis|project management|leadership|communication|teamwork|problem solving)\b'
    skills = re.findall(skills_pattern, resume_text.lower())
    unique_skills = list(set(skills))
    
    if unique_skills:
        report += "- Your resume demonstrates skills in: " + ", ".join(unique_skills) + "\n"
    
    # Look for experience indicators
    experience_pattern = r'(\d+)\s*(years|yrs|yr)\s*(experience|exp)'
    experience = re.search(experience_pattern, resume_text.lower())
    if experience:
        report += f"- You have {experience.group(1)} years of experience mentioned\n"
    
    report += "\n### 📈 Areas for Improvement:\n"
    
    if missing_keywords:
        report += "- Consider adding these keywords from the job description: " + ", ".join(missing_keywords[:10]) + "\n"
    
    # Check for quantifiable achievements
    quant_pattern = r'(increased|decreased|improved|reduced|saved|grew|developed|implemented)\s*(by|\s)\s*(\d+%|\$\d+|\d+)'
    quantifiable = re.findall(quant_pattern, resume_text.lower())
    if not quantifiable:
        report += "- Add more quantifiable achievements (e.g., 'increased sales by 20%')\n"
    
    # Check for action verbs
    action_verbs = r'(managed|led|developed|created|implemented|designed|built|increased|decreased|improved)'
    verbs = re.findall(action_verbs, resume_text.lower())
    if len(verbs) < 5:
        report += "- Use more action verbs to describe your accomplishments\n"
    
    report += "\n### 💡 Recommendations:\n"
    report += "- Tailor your resume to include more keywords from the job description\n"
    report += "- Use bullet points to highlight achievements rather than responsibilities\n"
    report += "- Include metrics to quantify your impact where possible\n"
    report += "- Ensure your most relevant experience is prominently featured\n"
    
    return report

# Sidebar
with st.sidebar:
    st.markdown("""
    <div style="text-align: center;">
        <h2>ResumeMatcher Pro</h2>
        <p>AI-Powered ATS Analysis</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### 📋 How It Works")
    st.markdown("""
    1. Upload your resume (PDF or DOCX)
    2. Paste the job description
    3. Click on either analysis button
    4. Get instant feedback on your resume
    """)
    
    st.markdown("---")
    
    st.markdown("### 💡 Tips for Success")
    st.markdown("""
    - Use standard section headings
    - Include keywords from the job description
    - Quantify your achievements
    - Keep formatting simple
    - Use action verbs
    """)
    
    st.markdown("---")
    
    st.markdown("### 🔧 Need Help?")
    st.markdown("""
    Check out our sample templates below for guidance on formatting your resume and job description.
    """)

# Main content
col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="card">
        <h3>📝 Job Description</h3>
    </div>
    """, unsafe_allow_html=True)
    input_text = st.text_area("Paste the job description below:", height=250, 
                             placeholder="Copy and paste the job description here...", label_visibility="collapsed")

with col2:
    st.markdown("""
    <div class="card">
        <h3>📄 Upload Resume</h3>
    </div>
    """, unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Choose a file", type=["pdf", "docx"], 
                                    help="PDF or DOCX files are supported", label_visibility="collapsed")

if uploaded_file is not None:
    st.markdown(f"""
    <div class="success-msg">
        ✅ Resume Uploaded Successfully: {uploaded_file.name}
    </div>
    """, unsafe_allow_html=True)

# Analysis buttons
col1, col2, col3 = st.columns([1, 1, 2])

with col1:
    submit1 = st.button("📊 Full Analysis", help="Get a detailed analysis of how your resume matches the job")

with col2:
    submit3 = st.button("🎯 Match Score", help="Get a percentage match score and missing keywords")

# Handle button actions
if submit1 or submit3:
    if uploaded_file is not None and input_text.strip() != "":
        with st.spinner("Analyzing your resume..."):
            progress_bar = st.progress(0)
            
            # Simulate progress
            for percent_complete in range(100):
                time.sleep(0.01)
                progress_bar.progress(percent_complete + 1)
            
            try:
                # Extract text from resume
                if uploaded_file.type == "application/pdf":
                    resume_text = extract_text_from_pdf(uploaded_file)
                else:
                    resume_text = extract_text_from_docx(uploaded_file)
                
                if not resume_text.strip():
                    st.markdown("""
                    <div class="error-msg">
                        ❌ Could not extract text from the resume. Please try another file.
                    </div>
                    """, unsafe_allow_html=True)
                    st.stop()
                
                # Calculate similarity
                similarity_score, features = calculate_similarity(input_text, resume_text)
                
                # Find missing keywords
                missing_keywords = find_missing_keywords(input_text, resume_text)
                
                if submit1:
                    # Generate detailed analysis
                    report = generate_analysis_report(input_text, resume_text, similarity_score, missing_keywords)
                    
                    # Display metrics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.markdown(f"""
                        <div class="metric-box">
                            <div class="metric-label">Match Score</div>
                            <div class="metric-value">{similarity_score*100:.1f}%</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col2:
                        # Count keywords in job description
                        job_keywords = extract_keywords(input_text)
                        st.markdown(f"""
                        <div class="metric-box">
                            <div class="metric-label">Job Keywords</div>
                            <div class="metric-value">{len(job_keywords)}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col3:
                        # Count keywords in resume
                        resume_keywords = extract_keywords(resume_text)
                        st.markdown(f"""
                        <div class="metric-box">
                            <div class="metric-label">Resume Keywords</div>
                            <div class="metric-value">{len(resume_keywords)}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col4:
                        st.markdown(f"""
                        <div class="metric-box">
                            <div class="metric-label">Missing Keywords</div>
                            <div class="metric-value">{len(missing_keywords)}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Display the report
                    st.markdown("""
                    <div class="section-divider"></div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown(report)
                
                if submit3:
                    # Show match percentage and keywords
                    st.markdown(f"""
                    <div class="metric-box" style="margin-bottom: 2rem;">
                        <div class="metric-label">Overall Match Score</div>
                        <div class="metric-value">{similarity_score*100:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Create a gauge chart for match percentage
                    fig = px.pie(
                        values=[similarity_score * 100, 100 - (similarity_score * 100)],
                        names=['Match', 'Gap'],
                        title='Resume Match Score',
                        color_discrete_sequence=['#2ecc71', '#e74c3c'],
                        hole=0.6
                    )
                    fig.update_layout(showlegend=False, annotations=[
                        dict(text=f'{similarity_score*100:.1f}%', x=0.5, y=0.5, font_size=20, showarrow=False)
                    ])
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Show missing keywords
                    if missing_keywords:
                        st.markdown("""
                        <div class="card">
                            <h3>🔍 Missing Keywords</h3>
                            <p>These important keywords from the job description are missing from your resume:</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        keywords_html = "<div style='margin-top: 1rem;'>"
                        for keyword in missing_keywords:
                            keywords_html += f"<span class='keyword-chip'>{keyword}</span>"
                        keywords_html += "</div>"
                        
                        st.markdown(keywords_html, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div class="success-msg">
                            🎉 Great! Your resume contains all the important keywords from the job description.
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Show matching keywords
                    job_keywords = extract_keywords(input_text)
                    resume_keywords = extract_keywords(resume_text)
                    matching_keywords = [kw for kw in job_keywords if kw in resume_keywords]
                    
                    if matching_keywords:
                        st.markdown("""
                        <div class="card">
                            <h3>✅ Matching Keywords</h3>
                            <p>These important keywords from the job description were found in your resume:</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        keywords_html = "<div style='margin-top: 1rem;'>"
                        for keyword in matching_keywords[:20]:
                            keywords_html += f"<span class='keyword-chip' style='background-color: #e8f5e9; color: #2e7d32;'>{keyword}</span>"
                        keywords_html += "</div>"
                        
                        st.markdown(keywords_html, unsafe_allow_html=True)
                
            except Exception as e:
                st.markdown(f"""
                <div class="error-msg">
                    ❌ An error occurred: {str(e)}
                </div>
                """, unsafe_allow_html=True)
    else:
        if uploaded_file is None:
            st.markdown("""
            <div class="warning-msg">
                ⚠️ Please upload your resume first.
            </div>
            """, unsafe_allow_html=True)
        if input_text.strip() == "":
            st.markdown("""
            <div class="warning-msg">
                ⚠️ Please provide a job description.
            </div>
            """, unsafe_allow_html=True)

# Add sample resume and job description
st.markdown("""
<div class="section-divider"></div>
""", unsafe_allow_html=True)

with st.expander("📋 Sample Resume and Job Description Templates", expanded=False):
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Sample Resume Template")
        st.code("""
John Doe
(123) 456-7890 | john.doe@email.com | linkedin.com/in/johndoe

SUMMARY
Experienced software developer with 5+ years in full-stack development...

SKILLS
Programming: Python, JavaScript, Java, SQL
Frameworks: React, Node.js, Django
Tools: Git, Docker, AWS

EXPERIENCE
Senior Developer, ABC Company (2020-Present)
- Developed and maintained web applications using React and Node.js
- Increased application performance by 30% through optimization techniques
- Led a team of 3 developers on a critical project

EDUCATION
BS in Computer Science, University of Example (2015-2019)
        """)
    
    with col2:
        st.subheader("Sample Job Description Template")
        st.code("""
Software Developer Job Description

We are looking for a skilled Software Developer to join our team. The ideal candidate will have experience in full-stack development and be proficient in JavaScript and Python.

Responsibilities:
- Develop and maintain web applications
- Collaborate with cross-functional teams
- Write clean, maintainable code

Requirements:
- 3+ years of experience in software development
- Proficiency in JavaScript and Python
- Experience with React and Node.js
- Knowledge of SQL databases
- Familiarity with AWS services
- Strong problem-solving skills
        """)

# Footer
st.markdown("""
<div class="section-divider"></div>

<div style="text-align: center; color: #666; padding: 2rem 0;">
    <p>ResumeMatcher Pro - AI-Powered ATS Resume Analysis</p>
    <p>Built BY Khushveer Singh</p>
</div>
""", unsafe_allow_html=True)