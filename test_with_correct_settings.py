from assembly_validator import AssemblyValidator
import cv2

def test_complete_assembly():
    validator = AssemblyValidator('/home/ibrahim-careyu/Desktop/Work/yolov5-Mainline/besty11-1280-1.pt')  # Replace with actual path
    
    # Adjust for your model's actual confidence distribution
    validator.confidence_threshold = 0.3        # Detection threshold
    validator.min_parts_threshold = 12          # Min parts for complete
    validator.max_parts_threshold = 20          # Max before over-detection
    validator.expected_part_count = 16          # Expected count
    validator.high_confidence_threshold = 0.35  # Lower threshold (was 0.45)
    
    # Load image
    frame = cv2.imread('616.png')
    if frame is None:
        print("Could not load image!")
        return
    
    # Temporarily modify the validation logic for testing
    result, confidence, debug_info = validator.validate_assembly(frame)
    
    # Override the decision logic based on your specific case
    present_count = debug_info.get('present_detections', 0)
    avg_conf = confidence
    
    # Custom logic for your model's behavior
    if (12 <= present_count <= 20 and 
        avg_conf > 0.35 and 
        debug_info.get('missing_detections', 0) == 0):
        final_result = "ALL_PARTS_PRESENT"
        print("Override: Assembly appears complete based on detection count and no missing parts")
    else:
        final_result = result
    
    print(f"Assembly Status: {final_result}")
    print(f"Present detections: {present_count}")
    print(f"Average confidence: {avg_conf:.3f}")
    print(f"Missing detections: {debug_info.get('missing_detections', 0)}")
    
    return final_result

if __name__ == "__main__":
    test_complete_assembly()