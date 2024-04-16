import speech_recognition as sr

def speech_to_text():
    # Initialize recognizer
    recognizer = sr.Recognizer()
    
    while True:  # Loop indefinitely
        # Use the microphone as source for input
        with sr.Microphone(device_index=3) as source:
            recognizer.adjust_for_ambient_noise(source)  # Adjusting for ambient noise
            print("Please speak now...")
            
            try:
                # Listen for the first phrase and extract it into audio data
                audio_data = recognizer.listen(source)  # Increased timeout
                
                # Recognize speech using Google Web Speech API
                # text = recognizer.recognize_google(audio_data, language="en-US")
                text = recognizer.recognize_google(audio_data, language="id-ID")
                print("You said: " + text)
                
                # Example condition to break the loop: when a specific phrase is recognized
                if text.lower() == "stop":
                    print("Exiting...")
                    break
                
            except sr.UnknownValueError:
                print("Google Web Speech API could not understand audio")
            except sr.RequestError as e:
                print("Could not request results from Google Web Speech API; {0}".format(e))
            except Exception as e:
                print(f"An error occurred: {e}")

# Call the function to start translating speech to text
speech_to_text()

