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
possible_paths = [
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

# Initialize session state for storing results
if 'results' not in st.session_state:
    st.session_state.results = []
if 'tesseract_path' not in st.session_state:
    st.session_state.tesseract_path = ''

# Document type patterns and extraction logic
DOCUMENT_PATTERNS = {
    'Driving License': {
        'keywords': ['driving licence', 'driving license', 'driver license', 'dl number', 'DLN', 'license number', 'dl no', 'license no', 'department of motor vehicles', 'dmv'],
        'fields': ['name', 'dl_number', 'DOB']
    },
    'Flood Certificate': {
        'keywords': ['flood certificate', 'flood determination', 'fema', 'flood zone', 'borrower'],
        'fields': ['borrower_name', 'customer_no', 'expire_date']
    },
    'W2': {
        'keywords': ['form w-2', 'w-2', 'wage and tax', 'employer identification number', 'ein', 'wages tips', 'social security', 'medicare wages'],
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
        images = convert_from_bytes(pdf_file.read())
        text = ""
        for image in images:
            text += pytesseract.image_to_string(image) + "\n"
        
        return text
    except Exception as e:
        st.error(f"PDF Processing Error: {str(e)}")
        return ""

def preprocess_image_for_ocr(image):
    """Preprocess image to improve OCR accuracy"""
    import cv2
    import numpy as np
    
    # Convert PIL Image to numpy array
    img_array = np.array(image)
    
    # Convert to grayscale
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array
    
    # Apply thresholding to get better contrast
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Denoise
    denoised = cv2.fastNlMeansDenoising(thresh)
    
    # Convert back to PIL Image
    from PIL import Image as PILImage
    processed_image = PILImage.fromarray(denoised)
    
    return processed_image

def extract_text_from_image(image):
    """Extract text from image using OCR with preprocessing"""
    try:
        # Check if tesseract is configured
        if not pytesseract.pytesseract.tesseract_cmd or not os.path.exists(pytesseract.pytesseract.tesseract_cmd):
            return "ERROR: Tesseract not configured. Please set the Tesseract path above."
        
        # Try multiple OCR configurations
        texts = []
        
        # Method 1: Original image with default config
        text1 = pytesseract.image_to_string(image)
        texts.append(text1)
        print(texts)                                    #For printing the OCR######################################
        
        # Method 2: Preprocessed image
        try:
            processed_image = preprocess_image_for_ocr(image)
            text2 = pytesseract.image_to_string(processed_image)
            texts.append(text2)
        except:
            pass
        
        # Method 3: With PSM 6 (Assume uniform block of text)
        custom_config = r'--oem 3 --psm 6'
        text3 = pytesseract.image_to_string(image, config=custom_config)
        texts.append(text3)
        
        # Combine all extracted texts (longest one is usually best)
        best_text = max(texts, key=len) if texts else ""
        
        return best_text
    except Exception as e:
        st.error(f"OCR Error: {str(e)}")
        return ""

def classify_document(text):
    """Classify document based on extracted text"""
    text_lower = text.lower()
    
    # More aggressive W2 detection
    w2_indicators = [
        'w-2', 'w2', 'form w-2', 'wage and tax',
        'employer identification', 'social security wages',
        'medicare wages', 'federal income tax withheld',
        'wages, tips', 'omb no. 1545'
    ]
    
    # Check for W2 first with lower threshold
    w2_matches = sum(1 for keyword in w2_indicators if keyword in text_lower)
    if w2_matches >= 1:
        return "W2"
    
    # Check other document types
    for doc_type, config in DOCUMENT_PATTERNS.items():
        if doc_type == "W2":
            continue  # Already checked above
        keyword_matches = sum(1 for keyword in config['keywords'] if keyword in text_lower)
        if keyword_matches >= 1:
            return doc_type
    
    return "Others"

def extract_name_generic(text):
    """Extract name from text - generic method"""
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
            if len(name) > 1 and name.lower() not in ['the', 'and', 'license', 'number', 'form']:
                return name
    return "Not Found"

def extract_dl_name(text):
    """Extract name specifically from driving license"""
    # Look for name patterns in driving license
    patterns = [
        # Pattern 1: After line numbers (1, 2, etc.) - common in licenses
        r'[12]\s+([A-Z]+)\s*\n\s*[12]\s+([A-Z]+)',  # 1 SAMPLE \n 2 JELANI
        r'(?:^|\n)\s*[12]\s+([A-Z][A-Z]+(?:\s+[A-Z]+)?)',  # Line with number prefix
        # Pattern 2: LAST name FIRST name format
        r'([A-Z]{4,})\s+([A-Z]{3,})',  # SAMPLE JELANI
        # Pattern 3: After "NAME" label
        r'[Nn][Aa][Mm][Ee][\s:]+([A-Z]+(?:\s+[A-Z]+)*)',
        # Pattern 4: Capitalized words (likely names)
        r'\b([A-Z]{2}[A-Z]+)\s+([A-Z]{2}[A-Z]+)\b',  # All caps name
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.MULTILINE)
        if match:
            if match.lastindex >= 2:
                # Two parts found (first and last name)
                part1 = match.group(1).strip()
                part2 = match.group(2).strip()
                # Check if they're valid name parts
                if is_valid_name_part(part1) and is_valid_name_part(part2):
                    return f"{part1} {part2}"
            elif match.lastindex == 1:
                name = match.group(1).strip()
                if is_valid_name_part(name):
                    return name
    
    return "Not Found"

def is_valid_name_part(text):
    """Check if text looks like a name"""
    if not text or len(text) < 2:
        return False
    
    invalid_words = [
        'driver', 'license', 'class', 'rest', 'none', 'exp', 'iss', 'dln',
        'sex', 'eyes', 'hair', 'height', 'weight', 'donor', 'veteran',
        'usa', 'arizona', 'address', 'phoenix', 'main'
    ]
    
    return text.lower() not in invalid_words

def extract_w2_employee_name(text):
    """Extract employee name specifically from W2 form"""
    # W2-specific patterns - look for employee name in box 'e'
    patterns = [
        # Pattern for "e Employee's first name and initial Last name"
        r"e\s+Employee['\u2019]?s\s+first\s+name.*?\n\s*([A-Z][a-z]+)\s+([A-Z][a-z]+)",
        # Look for text after "Employee's first name"
        r"Employee['\u2019]?s\s+first\s+name.*?\n\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
        # Pattern with Last name label
        r"Last\s+name\s*\n\s*([A-Z][a-z]+)",
        # Look for name pattern after employee fields (usually first and last name on separate lines)
        r"(?:first\s+name|initial).*?\n\s*([A-Z][a-z]+).*?\n.*?([A-Z][a-z]+)",
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if match:
            if match.lastindex >= 2:
                # If we captured both first and last name
                first_name = match.group(1).strip()
                last_name = match.group(2).strip()
                full_name = f"{first_name} {last_name}"
                if is_valid_name(full_name):
                    return full_name
            elif match.lastindex == 1:
                name = match.group(1).strip()
                if is_valid_name(name):
                    return name
    
    # Fallback: try to find name near "employee" keyword
    lines = text.split('\n')
    for i, line in enumerate(lines):
        if 'employee' in line.lower() and 'name' in line.lower():
            # Check next few lines for name pattern
            for j in range(i+1, min(i+5, len(lines))):
                name_match = re.search(r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)', lines[j])
                if name_match:
                    name = name_match.group(1).strip()
                    if is_valid_name(name):
                        return name
    
    return "Not Found"

def is_valid_name(name):
    """Validate if extracted text is likely a real name"""
    if not name or len(name) < 2:
        return False
    
    # Filter out common false positives
    invalid_words = [
        'form', 'wage', 'tax', 'statement', 'copy', 'employee', 'employer',
        'federal', 'return', 'department', 'treasury', 'revenue', 'service',
        'social', 'security', 'medicare', 'number', 'tips', 'compensation',
        'withheld', 'state', 'local', 'void', 'box', 'allocated'
    ]
    
    name_lower = name.lower()
    for word in invalid_words:
        if word in name_lower:
            return False
    
    # Name should contain at least one space (first + last name)
    # or be a single proper noun
    parts = name.split()
    if len(parts) >= 2 or (len(parts) == 1 and len(parts[0]) > 2):
        return True
    
    return False

def extract_dl_number(text):
    """Extract driving license number"""
    patterns = [
        r'[Dd][Ll]\s*[Nn][Uu][Mm][Bb][Ee][Rr]\s*[:\s]*([A-Z0-9]{6,15})',
        r'[Dd][Ll]\s*[Nn][Oo]\s*[:\s]*([A-Z0-9]{6,15})',
        r'[Ll]icense\s*[Nn]umber\s*[:\s]*([A-Z0-9]{6,15})',
        r'[Ll]icense\s*[Nn]o\s*[:\s]*([A-Z0-9]{6,15})',
        r'[Dd][Ll]\s*[#:\s]+([A-Z0-9]{6,15})',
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
        # Pattern 1: After DOB label
        r'DOB[:\s]+(\d{2}[/-]\d{2}[/-]\d{4})',
        r'[Dd][Oo][Bb]\s*[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{4})',
        # Pattern 2: After "3 DOB" format (line number)
        r'3\s+DOB\s+(\d{2}[/-]\d{2}[/-]\d{4})',
        # Pattern 3: Date of birth label
        r'[Dd]ate\s+of\s+[Bb]irth\s*[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{4})',
        r'[Bb]irth\s*[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{4})',
        # Pattern 4: Standalone date that looks like DOB (1900-2010)
        r'\b(\d{2}[/-]\d{2}[/-](?:19|20)\d{2})\b',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            date = match.group(1).strip()
            # Validate it's a reasonable birth date (year between 1920-2010)
            year_match = re.search(r'(19|20)\d{2}', date)
            if year_match:
                year = int(year_match.group(0))
                if 1920 <= year <= 2010:
                    return date
    
    return "Not Found"

def extract_ein(text):
    """Extract EIN (Employer Identification Number) - improved version"""
    patterns = [
        # Standard format with hyphen: XX-XXXXXXX
        r'(?:EIN|Employer.*?identification.*?number)[:\s]*(\d{2}-\d{7})',
        # Box b label with number
        r'b\s+Employer.*?identification.*?number.*?\n\s*(\d{2}-?\d{7})',
        # Just the number pattern near "employer" or "ein"
        r'(?:employer|EIN).*?(\d{2}-\d{7})',
        # Without hyphen but 9 digits
        r'(?:EIN|b\s+Employer)[:\s]*(\d{9})',
        # More flexible - find 9 digits near employer/EIN
        r'(?:employer.*?identification|EIN).*?(\d{8,9})',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            ein = match.group(1).strip()
            # Format EIN properly with hyphen if not present
            ein = re.sub(r'[^0-9]', '', ein)  # Remove non-digits
            if len(ein) == 9:
                return f"{ein[:2]}-{ein[2:]}"
            elif len(ein) == 8:
                # Sometimes OCR misses a digit
                return ein
    
    # Last resort: look for 9-digit numbers
    nine_digit = re.findall(r'\b\d{2}-?\d{7}\b', text)
    if nine_digit:
        return nine_digit[0]
    
    return "Not Found"

def extract_year(text):
    """Extract year from W2 - improved version"""
    # First, look for the year in the form title or prominent position
    patterns = [
        # Look for "Form W-2 YYYY" or "W-2 Wage and Tax Statement YYYY"
        r'[Ww]-?2.*?(?:Wage|Tax|Statement).*?(20\d{2})',
        # Look for year at the end of form title
        r'[Ww]-?2.*?(20\d{2})',
        # Look for "Copy X—To Be Filed" year pattern
        r'Copy\s+[A-Z].*?(20\d{2})',
        # Generic 4-digit year that looks like a form year
        r'\b(20\d{2})\b',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            year = match.group(1)
            year_int = int(year)
            # Validate year is reasonable (between 2000 and current year + 1)
            if 2000 <= year_int <= datetime.now().year + 1:
                return year
    
    # Fallback: Find all 4-digit years and return the most recent one
    all_years = re.findall(r'20\d{2}', text)
    if all_years:
        # Filter valid years
        valid_years = [y for y in all_years if 2000 <= int(y) <= datetime.now().year + 1]
        if valid_years:
            return max(valid_years)
    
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
            'name': extract_dl_name(text),
            'dl_number': extract_dl_number(text),
            'DOB': extract_dob(text)
        }
    
    elif doc_type == "Flood Certificate":
        fields = {
            'borrower_name': extract_name_generic(text),
            'customer_no': extract_customer_no(text),
            'expire_date': extract_expire_date(text)
        }
    
    elif doc_type == "W2":
        fields = {
            'employee_name': extract_w2_employee_name(text),
            'EIN': extract_ein(text),
            'year': extract_year(text)
        }
    
    elif doc_type == "Paystub":
        fields = {
            'employee_name': extract_name_generic(text),
            'employer_name': extract_name_generic(text),
            'net_pay': extract_net_pay(text)
        }
    
    elif doc_type == "Passport":
        fields = {
            'name': extract_name_generic(text),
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

# Check for OpenCV
try:
    import cv2
    opencv_available = True
except ImportError:
    opencv_available = False
    st.warning("⚠️ OpenCV not installed. Image preprocessing disabled. Install with: `pip install opencv-python`")

# Tesseract configuration section
if not tesseract_found:
    st.warning("⚠️ Tesseract OCR not found automatically. Please specify the path below.")
    tesseract_path_input = st.text_input(
        "Tesseract Executable Path",
        value=st.session_state.tesseract_path,
        placeholder=r"e.g., C:\Program Files\Tesseract-OCR\tesseract.exe",
        help="Enter the full path to tesseract.exe"
    )
    
    if st.button("Set Tesseract Path"):
        if os.path.exists(tesseract_path_input):
            pytesseract.pytesseract.tesseract_cmd = tesseract_path_input
            st.session_state.tesseract_path = tesseract_path_input
            st.success("✅ Tesseract path set successfully!")
            tesseract_found = True
            st.rerun()
        else:
            st.error("❌ Invalid path. Please check and try again.")
    
    st.info("""
    **How to find Tesseract path:**
    1. Open File Explorer
    2. Search for 'tesseract.exe' in C: drive
    3. Copy the full path (right-click file → Properties → Location + filename)
    4. Common paths:
       - `C:\\Program Files\\Tesseract-OCR\\tesseract.exe`
       - `C:\\Program Files (x86)\\Tesseract-OCR\\tesseract.exe`
    """)

st.markdown("---")

# File upload section
col1, col2 = st.columns([3, 1])

with col1:
    uploaded_file = st.file_uploader("Upload Document", type=['png', 'jpg', 'jpeg', 'pdf'])

# Process uploaded file automatically when file is uploaded
if uploaded_file:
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
                # Show OCR quality indicator
                text_length = len(extracted_text.strip())
                if text_length < 50:
                    st.warning(f"⚠️ Low text extraction ({text_length} characters). OCR may not be working properly.")
                
                # Show extracted text for debugging - ALWAYS visible for troubleshooting
                with st.expander("📄 View Extracted Text (for debugging)", expanded=True):
                    st.text_area("Extracted Text:", extracted_text, height=200)
                    st.info(f"**Text length:** {text_length} characters")
                
                # Classify document
                doc_type = classify_document(extracted_text)
                
                # Show classification confidence
                st.info(f"**Detected Document Type:** {doc_type}")
                
                # Extract fields
                key_fields = extract_fields(extracted_text, doc_type)
                
                # Check if this file was already processed
                file_already_processed = any(
                    result['name_of_document'] == uploaded_file.name 
                    for result in st.session_state.results
                )
                
                if not file_already_processed:
                    # Create result entry
                    result = {
                        'sno': len(st.session_state.results) + 1,
                        'name_of_document': uploaded_file.name,
                        'type_of_document': doc_type,
                        'key_fields': json.dumps(key_fields),
                        'datetime': datetime.now().strftime('%m/%d/%Y %H:%M:%S')
                    }
                    
                    st.session_state.results.append(result)
                    st.success(f"✅ Document processed successfully! Type: **{doc_type}**")
                    
                    # Show extracted fields in a nice format
                    st.subheader("🔍 Extracted Fields:")
                    col1, col2, col3 = st.columns(3)
                    
                    field_items = list(key_fields.items())
                    for idx, (key, value) in enumerate(field_items):
                        with [col1, col2, col3][idx % 3]:
                            st.metric(label=key.replace('_', ' ').title(), value=value)
                else:
                    st.info("ℹ️ This file has already been processed")
            
        except Exception as e:
            st.error(f"❌ Error processing document: {str(e)}")
            import traceback
            with st.expander("View Error Details"):
                st.code(traceback.format_exc())

st.markdown("---")

# Display results
st.subheader("📊 Processing Results")

if st.session_state.results:
    # Create DataFrame for display
    df_display = pd.DataFrame(st.session_state.results)
    
    # Display table
    st.dataframe(df_display, use_container_width=True, hide_index=True)
    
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
    st.dataframe(empty_df, use_container_width=True, hide_index=True)
    st.info("👆 Upload a document to get started")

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
    
    **3. W2 (Enhanced)**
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
    
    ---
    
    ### 🔧 Recent Improvements
    - ✅ Enhanced W2 name extraction
    - ✅ Improved EIN detection
    - ✅ Better year extraction
    - ✅ Auto-process on upload
    - ✅ Duplicate file detection
    """)