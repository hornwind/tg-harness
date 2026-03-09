#!/bin/bash

# Check if image file argument is provided
if [ $# -eq 0 ]; then
   echo "Usage: $0 <image-file>"
   exit 1
fi

IMAGE_FILE="$1"
API_URL="http://127.0.0.1:8000/v1/chat/completions"
MODEL="gemma-3n-e4b-it"
OUTPUT_FILE="${IMAGE_FILE}.txt"  # Adds .txt to the original filename (e.g., image.jpg.txt)

# Check if file exists
if [ ! -f "$IMAGE_FILE" ]; then
   echo "Error: File '$IMAGE_FILE' not found"
   exit 1
fi

# Create temporary payload file
TMP_PAYLOAD=$(mktemp)

# Generate the JSON payload
cat <<EOF > "$TMP_PAYLOAD"
{
 "model": "$MODEL",
 "messages": [
   {
     "role": "user",
     "content": [
       {"type": "text", "text": "Describe this image in detail"},
       {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,$(base64 -w 0 "$IMAGE_FILE")"}}
     ]
   }
 ]
}
EOF

echo "Generating description for $IMAGE_FILE..."

# Make the API request and save response
# curl -s -X POST \
#     -H "Content-Type: application/json" \
#     -d @"$TMP_PAYLOAD" \
#     "$API_URL" | jq -r '.choices[0].message.content' > "$OUTPUT_FILE"

curl -X POST \
    -H "Content-Type: application/json" \
    -d @"$TMP_PAYLOAD" \
    "$API_URL" | jq -r '.choices[0].message.content'

# Clean up
rm "$TMP_PAYLOAD"
echo "Description saved to $OUTPUT_FILE"
# cat "$OUTPUT_FILE"
