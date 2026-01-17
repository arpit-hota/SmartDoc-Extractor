import streamlit as st
import pandas as pd
import pytesseract
from PIL import Image
import fitz  # PyMuPDF
import re
import io
from datetime import datetime
import os

# Configure page
st.set_page_config(page_title="Document Classification & Key Field Extraction", layout="wide")

class DocumentProcessor:
    def __init__(self):
        self.document_types = {
            "Driving License": ["name", "dl number", "dob"],
            "Flood Certificate": ["borrower name", "customer no", "expire date"],
            "W2": ["employee name", "ein", "year"],
            "Paystub": ["employee name", "employer name", "net pay"],
            "Passport": ["name", "passport number", "country"],
            "Others": []
        }
    
    def extract_text_from_pdf(self, pdf_file):
        """Extract text from PDF files"""
        try:
            doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
            text = ""
            for page in doc:
                text += page.get_text()
            doc.close()
            return text
        except Exception as e:
            st.error(f"Error reading PDF: {e}")
            return ""
    
    def extract_text_from_image(self, image_file):
        """Extract text from image files using OCR"""
        try:
            image = Image.open(image_file)
            text = pytesseract.image_to_string(image)
            return text
        except Exception as e:
            st.error(f"Error processing image: {e}")
            return ""
    
    def identify_document_type(self, text):
        """Identify document type based on text content"""
        text_lower = text.lower()
        
        if any(keyword in text_lower for keyword in ["driver license", "driver's license", "driving license", "dln", "class d"]):
            return "Driving License"
        elif any(keyword in text_lower for keyword in ["flood", "fema", "nfip", "special flood hazard"]):
            return "Flood Certificate"
        elif any(keyword in text_lower for keyword in ["w-2", "w2", "wage and tax", "social security", "employer identification"]):
            return "W2"
        elif any(keyword in text_lower for keyword in ["paystub", "pay stub", "payroll", "net pay", "gross pay"]):
            return "Paystub"
        elif any(keyword in text_lower for keyword in ["passport", "pass port", "united states of america"]):
            return "Passport"
        else:
            return "Others"
    
    def extract_driving_license_fields(self, text):
        """Extract fields from Driving License"""
        fields = {"name": "", "dl number": "", "dob": ""}
        
        # Extract DL number (typically alphanumeric)
        dl_pattern = r'[A-Z][0-9]{7,8}'
        dl_matches = re.findall(dl_pattern, text)
        if dl_matches:
            fields["dl number"] = dl_matches[0]
        
        # Extract DOB (MM/DD/YYYY format)
        dob_pattern = r'\b(0[1-9]|1[0-2])/(0[1-9]|[12][0-9]|3[01])/(19|20)\d{2}\b'
        dob_matches = re.findall(dob_pattern, text)
        if dob_matches:
            fields["dob"] = '/'.join(dob_matches[0])
        
        # Extract name (simplified pattern)
        name_pattern = r'([A-Z][a-z]+ [A-Z][a-z]+)'
        name_matches = re.findall(name_pattern, text)
        if name_matches:
            fields["name"] = name_matches[0].lower()
        
        return fields
    
    def extract_flood_certificate_fields(self, text):
        """Extract fields from Flood Certificate"""
        fields = {"borrower name": "", "customer no": "", "expire date": ""}
        
        # Extract borrower name
        borrower_pattern = r'Borrower:\s*([A-Za-z ,]+)'
        borrower_match = re.search(borrower_pattern, text)
        if borrower_match:
            fields["borrower name"] = borrower_match.group(1).strip().lower()
        
        # Extract customer number
        customer_pattern = r'Customer Number\s*(\d+)'
        customer_match = re.search(customer_pattern, text)
        if customer_match:
            fields["customer no"] = customer_match.group(1)
        
        # Extract expire date
        expire_pattern = r'Expires:\s*(\d{2}-\d{2}-\d{4})'
        expire_match = re.search(expire_pattern, text)
        if expire_match:
            fields["expire date"] = expire_match.group(1)
        
        return fields
    
    def extract_w2_fields(self, text):
        """Extract fields from W2 form"""
        fields = {"employee name": "", "ein": "", "year": ""}
        
        # Extract employee name
        name_pattern = r"Employee's first name and initial\s*([A-Za-z]+)\s*Last name\s*([A-Za-z]+)"
        name_match = re.search(name_pattern, text)
        if name_match:
            fields["employee name"] = f"{name_match.group(1)} {name_match.group(2)}".lower()
        
        # Extract EIN
        ein_pattern = r"Employer identification number \(EIN\)\s*(\d{2}-\d{7})"
        ein_match = re.search(ein_pattern, text)
        if ein_match:
            fields["ein"] = ein_match.group(1)
        
        # Extract year
        year_pattern = r"Form W-2.*?(\d{4})"
        year_match = re.search(year_pattern, text)
        if year_match:
            fields["year"] = year_match.group(1)
        
        return fields
    
    def extract_paystub_fields(self, text):
        """Extract fields from Paystub"""
        fields = {"employee name": "", "employer name": "", "net pay": ""}
        
        # Extract employer name
        employer_pattern = r"EMPLOYER NAME/ADDRESS:\s*([A-Za-z ]+)"
        employer_match = re.search(employer_pattern, text)
        if employer_match:
            fields["employer name"] = employer_match.group(1).strip().lower()
        
        # Extract net pay
        net_pay_pattern = r"NET PAY\s*[\d,]+\s*([\d,]+\.\d{2})"
        net_pay_match = re.search(net_pay_pattern, text)
        if net_pay_match:
            fields["net pay"] = net_pay_match.group(1)
        
        return fields
    
    def extract_passport_fields(self, text):
        """Extract fields from Passport"""
        fields = {"name": "", "passport number": "", "country": ""}
        
        # Extract country (assuming USA passport)
        if "united states of america" in text.lower():
            fields["country"] = "USA"
        
        return fields
    
    def process_document(self, file, filename):
        """Main method to process document and extract fields"""
        file_extension = filename.split('.')[-1].lower()
        text = ""
        
        # Extract text based on file type
        if file_extension == "pdf":
            text = self.extract_text_from_pdf(file)
        elif file_extension in ["png", "jpg", "jpeg"]:
            text = self.extract_text_from_image(file)
        else:
            st.error(f"Unsupported file format: {file_extension}")
            return None
        
        if not text.strip():
            st.warning(f"No text could be extracted from {filename}")
            return None
        
        # Identify document type
        doc_type = self.identify_document_type(text)
        
        # Extract fields based on document type
        fields = {}
        if doc_type == "Driving License":
            fields = self.extract_driving_license_fields(text)
        elif doc_type == "Flood Certificate":
            fields = self.extract_flood_certificate_fields(text)
        elif doc_type == "W2":
            fields = self.extract_w2_fields(text)
        elif doc_type == "Paystub":
            fields = self.extract_paystub_fields(text)
        elif doc_type == "Passport":
            fields = self.extract_passport_fields(text)
        elif doc_type == "Others":
            fields = {}
        
        return {
            "name_of_document": filename,
            "type_of_document": doc_type,
            "key_fields": fields,
            "datetime": datetime.now().strftime("%m/%d/%Y %H:%M:%S")
        }

def main():
    st.title("Document Classification & Key Field Extraction")
    
    # Initialize processor
    processor = DocumentProcessor()
    
    # File upload section
    uploaded_files = st.file_uploader(
        "Upload documents", 
        type=["pdf", "png", "jpg", "jpeg"], 
        accept_multiple_files=True,
        help="Upload PDF or image files (PNG, JPG, JPEG)"
    )
    
    # Initialize session state for results
    if 'results' not in st.session_state:
        st.session_state.results = []
    
    # Process button
    if st.button("Process Documents") and uploaded_files:
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i, uploaded_file in enumerate(uploaded_files):
            status_text.text(f"Processing {uploaded_file.name}...")
            
            # Process document
            result = processor.process_document(uploaded_file, uploaded_file.name)
            
            if result:
                # Check if document already exists in results
                existing_doc = next((r for r in st.session_state.results if r["name_of_document"] == uploaded_file.name), None)
                if existing_doc:
                    # Update existing entry
                    idx = st.session_state.results.index(existing_doc)
                    st.session_state.results[idx] = result
                else:
                    # Add new entry
                    st.session_state.results.append(result)
            
            progress_bar.progress((i + 1) / len(uploaded_files))
        
        status_text.text("Processing complete!")
    
    # Display results in table format
    if st.session_state.results:
        st.subheader("Results")
        
        # Prepare data for display
        display_data = []
        for result in st.session_state.results:
            display_data.append({
                "sno": len(display_data) + 1,
                "name_of_document": result["name_of_document"],
                "type_of_document": result["type_of_document"],
                "key_fields": str(result["key_fields"]),
                "datetime": result["datetime"]
            })
        
        # Create DataFrame
        df = pd.DataFrame(display_data)
        
        # Display table
        st.dataframe(df, use_container_width=True)
        
        # Download button
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            df.to_excel(writer, sheet_name='Extracted_Data', index=False)
        
        st.download_button(
            label="Download Excel",
            data=output.getvalue(),
            file_name=f"extracted_document_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
            mime="application/vnd.ms-excel"
        )
    
    # Clear results button
    if st.button("Clear Results"):
        st.session_state.results = []
        st.rerun()

if __name__ == "__main__":
    main()