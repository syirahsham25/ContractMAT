import os
import re
import json
import pandas as pd
from pypdf import PdfReader
from openai import OpenAI

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def pdf_to_text(pdf_path):
    """Convert PDF to text"""
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


def openai_extract_info(text):
    """Use GPT model to extract contract details more accurately"""
    prompt = f"""
    You are a data extraction assistant. 
    Read the following contract text and return ONLY valid JSON (no explanations, no markdown).
    Use this structure exactly:

    {{
      "Academy_Name": "",
      "DfE_Number": "",
      "MAT_Name": "",
      "Document_Type": "",
      "Access_Contact_Name": "",
      "Access_Contact_Email": "",
      "Customer_Contact_Name": "",
      "Customer_Contact_Email": "",
      "Start_Date": "",
      "Permitted_Users": "",
      "Implementation": [],
      "Products": [
        {{"Product_Name": "", "Price_Per_Unit": "", "No_of_Units": "", "Annual_SaaS_Fee": ""}}
      ],
      "Annual_SaaS_Fee": "",
      "Customer_Success_Plan_Level": "",
      "Customer_Success_Plan_Fees": "",
      "Total_Annual_Fee": "",
      "Has_Product": false
    }}

    Text:
    {text}
    """

    try:
        response = client.responses.create(
            model="gpt-4.1-mini",   # can switch to gpt-4o or gpt-5 if available
            input=prompt,
            temperature=0,
            max_output_tokens=1200,
        )

        result_text = response.output_text.strip()

        if not result_text:
            print("⚠️ GPT returned empty output.")
            return {}

        if result_text.startswith("```"):
            result_text = result_text.strip("`json").strip("`")

        try:
            data = json.loads(result_text)
        except json.JSONDecodeError:
            print("⚠️ Could not parse GPT response as JSON. Here’s what it returned:")
            print(result_text[:500])
            data = {}

        return data

    except Exception as e:
        print(f"❌ Error calling GPT API: {e}")
        return {}


# 🧩 NEW FALLBACK CONTACT DETECTOR
def fallback_extract_contacts(text, result):
    """
    Improved fallback extractor for Access/Customer contact info.
    Captures both table-like and spaced-out formats (with or without | pipes).
    """
    clean_text = re.sub(r"[ \t]+", " ", text)

    # Match both pipe-style and spaced columns
    pipe_pattern = re.compile(
        r"(Access|Customer)\s*(?:\||\s)\s*([A-Za-z .,'\-&()]+?)\s*(?:\||\s)\s*([+\d\(\)\-\s]{6,})",
        re.IGNORECASE
    )
    spaced_pattern = re.compile(
        r"(?<![A-Za-z])\b(Access|Customer)\b\s+([A-Za-z .,'\-&()]+?)\s+([+\d\(\)\-\s]{6,})",
        re.IGNORECASE
    )

    matches = pipe_pattern.findall(clean_text) + spaced_pattern.findall(clean_text)

    for label, name, phone in matches:
        label = label.strip().lower()
        name = name.strip()
        phone = phone.strip()

        if label == "access":
            if not result.get("Access_Contact_Email"):
                result["Access_Contact_Email"] = phone
            if not result.get("Access_Contact_Name"):
                result["Access_Contact_Name"] = name
        elif label == "customer":
            if not result.get("Customer_Contact_Email"):
                result["Customer_Contact_Email"] = phone
            if not result.get("Customer_Contact_Name"):
                result["Customer_Contact_Name"] = name

    return result


# ✅ IMPROVED CLEANING FUNCTION
def clean_data_for_csv(data):
    """Clean and normalize extracted data before writing to CSV"""

    # 1️⃣ If Academy_Name contains 'Trust', treat it as MAT_Name instead
    if data.get("Academy_Name") and "trust" in data["Academy_Name"].lower():
        data["MAT_Name"] = data["Academy_Name"]
        data["Academy_Name"] = "N/A"

    # 2️⃣ Standardize Document_Type capitalization
    if data.get("Document_Type"):
        doc_type = data["Document_Type"].strip().lower().capitalize()
        data["Document_Type"] = doc_type
    else:
        data["Document_Type"] = "N/A"

    # 3️⃣ Handle Access_Contact_Info (email or phone)
    access_contact_raw = data.get("Access_Contact_Email", "")
    if "@" in access_contact_raw:
        data["Access_Contact_Info"] = access_contact_raw.strip()
    elif re.search(r"\b(?:\+?\d{1,3}[\s\-]?)?(?:\(?\d{2,4}\)?[\s\-]?)?\d{6,10}\b", access_contact_raw):
        data["Access_Contact_Info"] = re.sub(r"\s+", " ", access_contact_raw.strip())
    else:
        data["Access_Contact_Info"] = "N/A"
    data.pop("Access_Contact_Email", None)

    # 4️⃣ Handle Customer_Contact_Info (email or phone)
    customer_contact_raw = data.get("Customer_Contact_Email", "")
    if "@" in customer_contact_raw:
        data["Customer_Contact_Info"] = customer_contact_raw.strip()
    elif re.search(r"\b(?:\+?\d{1,3}[\s\-]?)?(?:\(?\d{2,4}\)?[\s\-]?)?\d{6,10}\b", customer_contact_raw):
        data["Customer_Contact_Info"] = re.sub(r"\s+", " ", customer_contact_raw.strip())
    else:
        data["Customer_Contact_Info"] = "N/A"
    data.pop("Customer_Contact_Email", None)

    # 5️⃣ Convert Has_Product to 'Y' or 'N'
    data["Has_Product"] = "Y" if data.get("Has_Product") else "N"

    # Fill missing with N/A
    cleaned = {}
    for key, value in data.items():
        if value is None or value == "" or value == []:
            cleaned[key] = "N/A"
        else:
            cleaned[key] = value

    return cleaned


if __name__ == "__main__":
    input_folder = "data/raw/"
    output_folder = "data/processed/"
    os.makedirs(output_folder, exist_ok=True)

    pdf_files = [f for f in os.listdir(input_folder) if f.lower().endswith(".pdf")]
    all_results = []

    if not pdf_files:
        print("⚠️ No PDF files found in data/raw/. Please add some contracts.")
    else:
        print(f"📄 Found {len(pdf_files)} PDF(s):\n")

        for i, filename in enumerate(pdf_files, 1):
            pdf_path = os.path.join(input_folder, filename)
            print(f"({i}/{len(pdf_files)}) Extracting {filename}...")

            try:
                text = pdf_to_text(pdf_path)
                result = openai_extract_info(text)
                result = fallback_extract_contacts(text, result)
                result["Source_File"] = filename

                # Clean *before saving or adding to CSV*
                cleaned = clean_data_for_csv(result)

                # Ensure Has_Product exists after cleaning
                if "Has_Product" not in cleaned:
                    cleaned["Has_Product"] = "Y" if cleaned.get("Products") != "N/A" else "N"

                # Save individual JSON output
                json_output = os.path.join(
                    output_folder, filename.replace(".pdf", "_output.json")
                )
                with open(json_output, "w", encoding="utf-8") as f:
                    json.dump(cleaned, f, indent=4)

                all_results.append(cleaned)

               

                print(f"✅ Saved extracted data to {json_output}\n")
            except Exception as e:
                print(f"❌ Error processing {filename}: {e}")

        # --- COMBINE INTO CSV ---
        if all_results:
            csv_path = os.path.join(output_folder, "all_contracts.csv")
            df = pd.DataFrame(all_results)

            # Flatten lists (Products, Implementation)
            df["Products"] = df["Products"].apply(
                lambda x: "; ".join(
                    [f"{p['Product_Name']} (x{p['No_of_Units']})" for p in x]
                )
                if isinstance(x, list)
                else "N/A"
            )
            df["Implementation"] = df["Implementation"].apply(
                lambda x: "; ".join(x) if isinstance(x, list) else "N/A"
            )

            # Fill blanks with N/A
            df = df.fillna("N/A")

            # --- Reorder columns ---
            cols = df.columns.tolist()

            # Move Source_File to the front
            if "Source_File" in cols:
                cols.insert(0, cols.pop(cols.index("Source_File")))

            # Move Has_Product before Start_Date
            if "Has_Product" in cols and "Start_Date" in cols:
                cols.insert(cols.index("Start_Date"), cols.pop(cols.index("Has_Product")))

            # Move Access_Contact_Info after Access_Contact_Name
            if "Access_Contact_Info" in cols and "Access_Contact_Name" in cols:
                cols.insert(cols.index("Access_Contact_Name") + 1, cols.pop(cols.index("Access_Contact_Info")))

            # Move Customer_Contact_Info after Customer_Contact_Name
            if "Customer_Contact_Info" in cols and "Customer_Contact_Name" in cols:
                cols.insert(cols.index("Customer_Contact_Name") + 1, cols.pop(cols.index("Customer_Contact_Info")))

            df = df[cols]

            # Safe saving even if file is open
            try:
                df.to_csv(csv_path, index=False)
                print(f"📊 Combined CSV saved to: {csv_path}\n")
            except PermissionError:
                alt_path = csv_path.replace(".csv", "_new.csv")
                df.to_csv(alt_path, index=False)
                print(f"⚠️ Could not overwrite all_contracts.csv (maybe it's open).")
                print(f"✅ Saved as: {alt_path}\n")

        print("🎉 All PDFs processed and combined successfully!")
