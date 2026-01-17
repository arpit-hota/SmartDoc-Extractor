import streamlit as st
import pandas as pd
from datetime import datetime
import os
import json
from PIL import Image
import pytesseract
import re
import PyPDF2
from pdf2image import convert_from_bytes
import io

# Configure page
st.set_page_config(page_title="Document Classification & Extraction", layout="wide")

# Try to set Tesseract path automatically
import platform
import os.path

# Attempt to find and set Tesseract path
possible_paths = [  #location of the file
    r'Tesseract-OCR\tesseract.exe'
    r'C:\Program Files\Tesseract-OCR\tesseract.exe',
    r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
    r'C:\Users\{}\AppData\Local\Programs\Tesseract-OCR\tesseract.exe'.format(os.environ.get('USERNAME', '')),
    '/usr/bin/tesseract',
    '/usr/local/bin/tesseract',
    '/opt/homebrew/bin/tesseract',
]

tesseract_found = False
for path in possible_paths:
    if os.path.exists(path):
        pytesseract.pytesseract.tesseract_cmd = path
        tesseract_found = True
        break

# Try to find Poppler path
poppler_paths = [   ##location of the file
    r'C:\Program Files\poppler-25.11.0\Library\bin'
    r'poppler\Library\bin'
    r'C:\Program Files\poppler\Library\bin',
    r'C:\Program Files (x86)\poppler\Library\bin',
    r'C:\poppler\Library\bin',
    r'C:\Program Files\poppler-24.08.0\Library\bin',
    r'C:\Program Files\poppler\bin',
    '/usr/bin',
    '/usr/local/bin',
    '/opt/homebrew/bin',
]

poppler_found = False
poppler_path = None
for path in poppler_paths:
    if os.path.exists(path):
        poppler_path = path
        poppler_found = True
        break

# Initialize session state for storing results
if 'results' not in st.session_state:
    st.session_state.results = []
if 'tesseract_path' not in st.session_state:
    st.session_state.tesseract_path = ''
if 'poppler_path' not in st.session_state:
    st.session_state.poppler_path = ''

# Document type patterns and extraction logic
DOCUMENT_PATTERNS = {
    'Driving License': {
        'keywords': ['driving licence', 'driving license', 'driver license', 'dl number', 'license number', 'dl no', 'license no', 'department of motor vehicles', 'dmv'],
        'fields': ['name', 'dl_number', 'DOB']
    },
    'Flood Certificate': {
        'keywords': ['flood certificate', 'flood determination', 'fema', 'flood zone', 'borrower'],
        'fields': ['borrower_name', 'customer_no', 'expire_date']
    },
    'W2': {
        'keywords': ['form w-2', 'wage and tax', 'employer identification number', 'ein', 'wages tips'],
        'fields': ['employee_name', 'EIN', 'year']
    },
    'Paystub': {
        'keywords': ['pay stub', 'paystub', 'earnings statement', 'net pay', 'gross pay', 'pay period'],
        'fields': ['employee_name', 'employer_name', 'net_pay']
    },
    'Passport': {
        'keywords': ['passport', 'passport no', 'nationality', 'date of birth', 'place of birth'],
        'fields': ['name', 'passport_number', 'country']
    }
}

def extract_text_from_pdf(pdf_file):
    """Extract text from PDF file"""
    try:
        # First, try to extract text directly from PDF
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        
        # If text is extracted successfully, return it
        if text.strip():
            return text
        
        # If no text found (scanned PDF), use OCR
        pdf_file.seek(0)  # Reset file pointer
        
        # Check if poppler is configured
        if st.session_state.poppler_path and os.path.exists(st.session_state.poppler_path):
            images = convert_from_bytes(pdf_file.read(), poppler_path=st.session_state.poppler_path)
        elif poppler_path and os.path.exists(poppler_path):
            images = convert_from_bytes(pdf_file.read(), poppler_path=poppler_path)
        else:
            # Try without specifying path (works if poppler is in PATH)
            try:
                images = convert_from_bytes(pdf_file.read())
            except Exception as e:
                return "ERROR: Poppler not configured. Please set the Poppler path above to process scanned PDFs."
        
        text = ""
        for image in images:
            text += pytesseract.image_to_string(image) + "\n"
        
        return text
    except Exception as e:
        st.error(f"PDF Processing Error: {str(e)}")
        return ""

def extract_text_from_image(image):
    """Extract text from image using OCR"""
    try:
        # Check if tesseract is configured
        if not pytesseract.pytesseract.tesseract_cmd or not os.path.exists(pytesseract.pytesseract.tesseract_cmd):
            return "ERROR: Tesseract not configured. Please set the Tesseract path above."
        
        text = pytesseract.image_to_string(image)
        return text
    except Exception as e:
        st.error(f"OCR Error: {str(e)}")
        return ""

def classify_document(text):
    """Classify document based on extracted text"""
    text_lower = text.lower()
    
    # Check filename and content
    for doc_type, config in DOCUMENT_PATTERNS.items():
        keyword_matches = sum(1 for keyword in config['keywords'] if keyword in text_lower)
        if keyword_matches >= 1:  # At least 1 keyword must match
            return doc_type
    
    return "Others"

def extract_name(text):
    """Extract name from text"""
    patterns = [
        r'[Nn]ame\s*[:\s]+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)',
        r'[Nn]ame\s*[:\s]+([a-zA-Z]+(?:\s+[a-zA-Z]+)*)',
        r'^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.MULTILINE)
        if match:
            name = match.group(1).strip()
            # Filter out common non-name words
            if len(name) > 1 and name.lower() not in ['the', 'and', 'license', 'number']:
                return name
    return "Not Found"

def extract_dl_number(text):
    """Extract driving license number"""
    patterns = [
        r'[Dd][Ll]\s*[Nn][Uu][Mm][Bb][Ee][Rr]\s*[:\s]*([A-Z0-9]{6,15})',
        r'[Dd][Ll]\s*[Nn][Oo]\s*[:\s]*([A-Z0-9]{6,15})',
        r'[Ll]icense\s*[Nn]umber\s*[:\s]*([A-Z0-9]{6,15})',
        r'[Ll]icense\s*[Nn]o\s*[:\s]*([A-Z0-9]{6,15})',
        r'[Dd][Ll]\s*[#:\s]+([A-Z0-9]{6,15})',
        # More flexible pattern for numbers after DL
        r'[Dd][Ll][^0-9]*?(\d{6,15})',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return "Not Found"

def extract_dob(text):
    """Extract date of birth"""
    patterns = [
        r'[Dd][Oo][Bb]\s*[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{4})',
        r'[Dd]ate\s+of\s+[Bb]irth\s*[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{4})',
        r'[Bb]irth\s*[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{4})',
        r'DOB\s*[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{4})',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return "Not Found"

def extract_ein(text):
    """Extract EIN (Employer Identification Number)"""
    patterns = [
        r'EIN[:\s]*(\d{2}-\d{7})',
        r'Employer.*?(\d{2}-\d{7})',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()
    return "Not Found"

def extract_year(text):
    """Extract year from W2"""
    pattern = r'20\d{2}'
    matches = re.findall(pattern, text)
    if matches:
        return max(matches)  # Return the most recent year
    return "Not Found"

def extract_customer_no(text):
    """Extract customer number"""
    patterns = [
        r'[Cc]ustomer\s*[Nn]o?[:.#\s]*([A-Z0-9]{6,15})',
        r'[Aa]ccount\s*[Nn]o?[:.#\s]*([A-Z0-9]{6,15})',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()
    return "Not Found"

def extract_expire_date(text):
    """Extract expiration date"""
    patterns = [
        r'[Ee]xpir(?:e|ation)[:\s]*(\d{2}[/-]\d{2}[/-]\d{4})',
        r'[Vv]alid\s*[Uu]ntil[:\s]*(\d{2}[/-]\d{2}[/-]\d{4})',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()
    return "Not Found"

def extract_passport_number(text):
    """Extract passport number"""
    patterns = [
        r'[Pp]assport\s*[Nn]o?[:.#\s]*([A-Z0-9]{6,9})',
        r'[Nn]o?[:.#\s]*([A-Z]\d{7,8})',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()
    return "Not Found"

def extract_country(text):
    """Extract country from passport"""
    countries = ['USA', 'India', 'UK', 'Canada', 'Australia', 'Germany', 'France']
    text_upper = text.upper()
    
    for country in countries:
        if country.upper() in text_upper:
            return country
    return "Not Found"

def extract_net_pay(text):
    """Extract net pay from paystub"""
    patterns = [
        r'[Nn]et\s*[Pp]ay[:\s]*\$?([\d,]+\.?\d*)',
        r'[Tt]ake\s*[Hh]ome[:\s]*\$?([\d,]+\.?\d*)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()
    return "Not Found"

def extract_fields(text, doc_type):
    """Extract fields based on document type"""
    fields = {}
    
    if doc_type == "Driving License":
        fields = {
            'name': extract_name(text),
            'dl_number': extract_dl_number(text),
            'DOB': extract_dob(text)
        }
    
    elif doc_type == "Flood Certificate":
        fields = {
            'borrower_name': extract_name(text),
            'customer_no': extract_customer_no(text),
            'expire_date': extract_expire_date(text)
        }
    
    elif doc_type == "W2":
        fields = {
            'employee_name': extract_name(text),
            'EIN': extract_ein(text),
            'year': extract_year(text)
        }
    
    elif doc_type == "Paystub":
        fields = {
            'employee_name': extract_name(text),
            'employer_name': extract_name(text),
            'net_pay': extract_net_pay(text)
        }
    
    elif doc_type == "Passport":
        fields = {
            'name': extract_name(text),
            'passport_number': extract_passport_number(text),
            'country': extract_country(text)
        }
    
    return fields

def save_to_excel(results):
    """Save results to Excel file and return as bytes"""
    if not results:
        return None
    
    df = pd.DataFrame(results)
    
    # Create Excel file in memory
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Document Extraction')
    
    output.seek(0)
    return output

# UI Layout
st.title("📄 Document Classification & Key Field Extraction")

# Configuration section for Tesseract and Poppler
config_needed = not tesseract_found or not poppler_found

if config_needed:
    with st.expander("⚙️ Configuration (Required)", expanded=True):
        col1, col2 = st.columns(2)
        
        # Tesseract Configuration
        with col1:
            st.subheader("🔍 Tesseract OCR")
            if not tesseract_found:
                st.warning("⚠️ Not found automatically")
            else:
                st.success("✅ Found automatically")
            
            tesseract_path_input = st.text_input(
                "Tesseract Path",
                value=st.session_state.tesseract_path,
                placeholder=r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                help="Full path to tesseract.exe"
            )
            
            if st.button("Set Tesseract", key="set_tess"):
                if os.path.exists(tesseract_path_input):
                    pytesseract.pytesseract.tesseract_cmd = tesseract_path_input
                    st.session_state.tesseract_path = tesseract_path_input
                    st.success("✅ Tesseract configured!")
                    tesseract_found = True
                    st.rerun()
                else:
                    st.error("❌ Invalid path")
            
            st.caption("""
            **Common paths:**
            - `C:\\Program Files\\Tesseract-OCR\\tesseract.exe`
            - `C:\\Program Files (x86)\\Tesseract-OCR\\tesseract.exe`
            """)
        
        # Poppler Configuration
        with col2:
            st.subheader("📄 Poppler (PDF Support)")
            if not poppler_found:
                st.warning("⚠️ Not found automatically")
            else:
                st.success("✅ Found automatically")
            
            poppler_path_input = st.text_input(
                "Poppler Bin Path",
                value=st.session_state.poppler_path,
                placeholder=r"C:\Program Files\poppler\Library\bin",
                help="Path to poppler's bin folder (not the exe)"
            )
            
            if st.button("Set Poppler", key="set_pop"):
                if os.path.exists(poppler_path_input):
                    st.session_state.poppler_path = poppler_path_input
                    st.success("✅ Poppler configured!")
                    poppler_found = True
                    st.rerun()
                else:
                    st.error("❌ Invalid path")
            
            st.caption("""
            **Common paths:**
            - `C:\\Program Files\\poppler\\Library\\bin`
            - `C:\\poppler-24.08.0\\Library\\bin`
            """)
        
        st.info("""
        **How to find paths:**
        1. Open File Explorer
        2. Search for 'tesseract.exe' or 'pdftoppm.exe' in C: drive
        3. Copy the folder path
        4. For Tesseract: include \\tesseract.exe
        5. For Poppler: just the bin folder path
        """)

st.markdown("---")

# File upload section
col1, col2 = st.columns([3, 1])

with col1:
    uploaded_file = st.file_uploader(
        "Upload document",
        type=["png", "jpg", "jpeg", "pdf"],
        label_visibility="collapsed"
    )

    ##uploaded_file = st.file_uploader("", type=['png', 'jpg', 'jpeg', 'pdf'])

with col2:
    upload_button = st.button("Upload", type="primary", width='stretch' )  #use_container_width=True

st.markdown("---")

# Process uploaded file
if uploaded_file and upload_button:
    with st.spinner("Processing document..."):
        try:
            # Determine file type and extract text
            if uploaded_file.type == 'application/pdf':
                # Handle PDF files
                extracted_text = extract_text_from_pdf(uploaded_file)
            else:
                # Handle image files
                image = Image.open(uploaded_file)
                extracted_text = extract_text_from_image(image)
            
            if not extracted_text.strip():
                st.error("❌ No text could be extracted from the document")
            else:
                # Show extracted text for debugging (optional)
                with st.expander("📄 View Extracted Text"):
                    st.text(extracted_text)
                
                # Classify document
                doc_type = classify_document(extracted_text)
                
                # Extract fields
                key_fields = extract_fields(extracted_text, doc_type)
                
                # Create result entry
                result = {
                    'sno': len(st.session_state.results) + 1,
                    'name_of_document': uploaded_file.name,
                    'type_of_document': doc_type,
                    'key_fields': json.dumps(key_fields),
                    'datetime': datetime.now().strftime('%m/%d/%Y %H:%M:%S')
                }
                
                st.session_state.results.append(result)
                st.success(f"✅ Document processed successfully! Type: {doc_type}")
                
                # Show extracted fields
                with st.expander("🔍 View Extracted Fields"):
                    st.json(key_fields)
            
        except Exception as e:
            st.error(f"❌ Error processing document: {str(e)}")
            import traceback
            st.error(traceback.format_exc())

# Display results
st.subheader("Response")

if st.session_state.results:
    # Create DataFrame for display
    df_display = pd.DataFrame(st.session_state.results)
    
    # Display table
    st.dataframe(df_display, width='stretch', hide_index=True) #use_container_width=True
    
    # Download and Clear buttons
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        # Generate Excel file
        excel_data = save_to_excel(st.session_state.results)
        if excel_data:
            filename = f"document_extraction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
            st.download_button(
                label="💾 Download Excel",
                data=excel_data,
                file_name=filename,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary"
            )
    
    with col2:
        if st.button("🗑️ Clear Results"):
            st.session_state.results = []
            st.rerun()
else:
    # Display empty table
    empty_df = pd.DataFrame(columns=['sno', 'name_of_document', 'type_of_document', 'key_fields', 'datetime'])
    for i in range(1, 7):
        empty_df.loc[i] = [i, '', '', '', '']
    
    st.dataframe(empty_df, width='stretch', hide_index=True)    #use_container_width=True

# Sidebar with document type information
with st.sidebar:
    st.header("📋 Supported Documents")
    st.markdown("""
    **1. Driving License**
    - Name
    - DL Number
    - DOB
    
    **2. Flood Certificate**
    - Borrower Name
    - Customer No
    - Expire Date
    
    **3. W2**
    - Employee Name
    - EIN
    - Year
    
    **4. Paystub**
    - Employee Name
    - Employer Name
    - Net Pay
    
    **5. Passport**
    - Name
    - Passport Number
    - Country
    
    **6. Others**
    - No specific fields
    """)