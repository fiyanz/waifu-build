from src.services.gemini_service import waifu_response


while True:
    master_prompt = input("You: ")
    response = waifu_response(master_prompt)
    print("Kurisu: " + response)