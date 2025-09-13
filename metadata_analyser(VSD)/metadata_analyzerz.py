# Image metadata analyzer with OCR
from PIL import Image, ExifTags
import exifread
import cv2
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
from pytesseract import Output

# Camera info function
def camera_info(img_path):
    print("=== CAMERA INFO ===")
    
    try:
        img = Image.open(img_path)
        exif = img._getexif()
        
        if not exif:
            print("No camera info")
            return
            
        found_camera = False
        for tag_id, value in exif.items():
            tag_name = ExifTags.TAGS.get(tag_id, tag_id)
            
            if tag_name in ["Make", "Model", "Software"]:
                print(f"{tag_name}: {value}")
                found_camera = True
                
        if not found_camera:
            print("No camera details found")
            
    except Exception as e:
        print("Error:", e)

# Date info function
def date_info(img_path):
    print("\n=== DATE INFO ===")
    
    try:
        with open(img_path, 'rb') as f:
            tags = exifread.process_file(f)
        
      
        important_dates = [
            'EXIF DateTimeOriginal',
            'Image DateTime',
            'EXIF DateTimeDigitized'
        ]
        
        found_date = False
        for date_tag in important_dates:
            if date_tag in tags:
                print(f"{date_tag}: {tags[date_tag]}")
                found_date = True
                
        if not found_date:
            print("No date info found")
            
    except Exception as e:
        print("Error:", e)

# GPS info function
def gps_info(img_path):
    print("\n=== LOCATION INFO ===")
    
    try:
        with open(img_path, 'rb') as f:
            tags = exifread.process_file(f)
        
        gps_tags = [tag for tag in tags.keys() if tag.startswith('GPS')]
        
        if gps_tags:
            print("✓ GPS data found!")
            print(f"Number of GPS tags: {len(gps_tags)}")
            
            # Show some GPS details
            gps_details = [
                'GPS GPSLatitude',
                'GPS GPSLongitude', 
                'GPS GPSAltitude'
            ]
            
            for detail in gps_details:
                if detail in tags:
                    print(f"{detail}: {tags[detail]}")
        else:
            print("✗ No GPS data")
            
    except Exception as e:
        print("Error:", e)

# Text detection function (OCR)
def text_detection(img_path):
    print("\n=== TEXT DETECTION ===")
    
    try:
        # Read image with OpenCV
        img = cv2.imread(img_path)
        
        if img is None:
            print("Could not read image for text detection")
            return
            
        # Convert to grayscale (better for text detection)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Use tesseract to find text
        data = pytesseract.image_to_data(gray, output_type=Output.DICT)
        
        # Look for text with good confidence
        found_text = []
        for i in range(len(data['text'])):
            confidence = int(data['conf'][i])
            text = data['text'][i].strip()
            
            # Only show text with confidence > 30
            if confidence > 30 and len(text) > 1:
                found_text.append(text)
        
        if found_text:
            print("✓ Found text in image!")
            print("Detected text:", " | ".join(found_text[:5]))  # Show first 5 pieces
            print(f"Total text items found: {len(found_text)}")
        else:
            print("No text detected")
            
    except Exception as e:
        print("Text detection error:", e)
        print("Note: You might need to install Tesseract OCR on your computer")

# Main function
def analyze_my_image(img_path):
    print("🔍 IMAGE METADATA ANALYZER")
    print("=" * 40)
    print("Analyzing:", img_path)
    print()
    
    # Run all analysis
    camera_info(img_path)
    date_info(img_path)
    gps_info(img_path)
    text_detection(img_path)
    
    print("\n" + "=" * 40)
    print("Analysis complete!")

analyze_my_image("images.png")  #Change this to your image name!


def basic_file_info(img_path):
    print("=== FILE INFO ===")
    try:
        img = Image.open(img_path)
        print(f"Format: {img.format}")
        print(f"Size: {img.size[0]} x {img.size[1]} pixels")
        print(f"Mode: {img.mode}")
    except Exception as e:
        print("Error:", e)


def show_all_metadata(img_path):
    print("\n=== ALL METADATA TAGS ===")
    try:
        with open(img_path, 'rb') as f:
            tags = exifread.process_file(f)
        
        if tags:
            for tag in list(tags.keys())[:10]:  
                print(f"{tag}: {tags[tag]}")
            if len(tags) > 10:
                print(f"... and {len(tags) - 10} more tags")
        else:
            print("No metadata tags found")
    except Exception as e:
        print("Error:", e)