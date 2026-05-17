# ============================================================
# Tello Drone Controller + Voice Command Recognition
#                        + AI Vision Target Tracking
#
# Install these libraries before running:
#   pip install djitellopy openai sounddevice numpy scipy opencv-python
#
# Steps:
#   1. Connect your computer to the Tello drone's WiFi
#   2. Run this file: python drone_controller.py
#   3. Use the menu to fly manually, or choose option 12
#      to speak a command and have the drone execute it
# ============================================================

import time
import threading
import base64
import numpy as np
import cv2
from djitellopy import Tello
from openai import OpenAI
import sounddevice as sd
from scipy.io.wavfile import write as wav_write


# ---- Settings you can change --------------------------------

MOVE_CM      = 30    # how far the drone moves each time (centimetres)
ROTATE_DEG   = 90    # how far the drone rotates each time (degrees)
RECORD_SECS  = 5     # maximum recording time for a voice command (seconds)
SAMPLE_RATE  = 16000 # microphone sample rate (Whisper needs 16000)
TRACK_STEPS  = 10    # how many tracking adjustments to make before stopping
NUDGE_CM     = 20    # small distance used for centering adjustments (centimetres)

# -------------------------------------------------------------


# Create the drone object
drone = Tello()

# Connect to the drone and print the battery level
print("Connecting to drone...")
drone.connect()
print("Connected! Battery: " + str(drone.get_battery()) + "%")


# ---- Ask for the OpenAI API key (needed for voice commands) -

print("")
print("Enter your OpenAI API key to use voice commands.")
print("Press ENTER to skip if you only want manual control.")
openai_key = input("OpenAI API Key: ").strip()


# ============================================================
# MOVEMENT FUNCTIONS
# ============================================================

def takeoff():
    # Lifts the drone off the ground
    print("Taking off...")
    drone.takeoff()
    print("In the air.")

def land():
    # Brings the drone back down safely
    print("Landing...")
    drone.land()
    print("Landed.")

def move_forward():
    # Flies the drone straight ahead
    print("Moving forward " + str(MOVE_CM) + " cm...")
    drone.move_forward(MOVE_CM)
    print("Done.")

def move_backward():
    # Flies the drone straight back
    print("Moving backward " + str(MOVE_CM) + " cm...")
    drone.move_back(MOVE_CM)
    print("Done.")

def move_left():
    # Slides the drone to the left
    print("Moving left " + str(MOVE_CM) + " cm...")
    drone.move_left(MOVE_CM)
    print("Done.")

def move_right():
    # Slides the drone to the right
    print("Moving right " + str(MOVE_CM) + " cm...")
    drone.move_right(MOVE_CM)
    print("Done.")

def move_up():
    # Gains altitude
    print("Going up " + str(MOVE_CM) + " cm...")
    drone.move_up(MOVE_CM)
    print("Done.")

def move_down():
    # Loses altitude without landing
    print("Going down " + str(MOVE_CM) + " cm...")
    drone.move_down(MOVE_CM)
    print("Done.")

def rotate_clockwise():
    # Spins the drone to the right
    print("Rotating clockwise " + str(ROTATE_DEG) + " degrees...")
    drone.rotate_clockwise(ROTATE_DEG)
    print("Done.")

def rotate_counter_clockwise():
    # Spins the drone to the left
    print("Rotating counter-clockwise " + str(ROTATE_DEG) + " degrees...")
    drone.rotate_counter_clockwise(ROTATE_DEG)
    print("Done.")

def emergency_stop():
    # Cuts the motors immediately
    print("EMERGENCY STOP - motors off now.")
    drone.emergency()


# ============================================================
# VOICE COMMAND FUNCTIONS
# ============================================================

def record_and_transcribe():
    # Records audio from the microphone and returns the
    # transcribed text as a string using OpenAI Whisper.
    # Returns an empty string if something goes wrong.

    print("")
    print("Listening... speak your command now.")
    print("Press ENTER to stop early (max " + str(RECORD_SECS) + " seconds).")

    # This list stores the small chunks of recorded audio
    recorded_chunks = []

    # This flag is used to tell the recording thread to stop
    stop_recording = threading.Event()

    # This inner function runs in the background and captures audio
    def record_audio():
        chunk_duration    = 0.5
        samples_per_chunk = int(SAMPLE_RATE * chunk_duration)
        total_elapsed     = 0.0

        while not stop_recording.is_set() and total_elapsed < RECORD_SECS:
            chunk = sd.rec(
                samples_per_chunk,
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocking=True
            )
            recorded_chunks.append(chunk)
            total_elapsed += chunk_duration

        stop_recording.set()

    # Start recording in the background thread
    recording_thread = threading.Thread(target=record_audio, daemon=True)
    recording_thread.start()

    # Wait here until the user presses ENTER or time runs out
    input()
    stop_recording.set()
    recording_thread.join(timeout=2)

    # If nothing was recorded, return empty
    if len(recorded_chunks) == 0:
        print("Nothing was recorded.")
        return ""

    # Stitch all the chunks together into one audio array
    full_audio = np.concatenate(recorded_chunks, axis=0)

    # Save the audio to a temporary WAV file
    wav_path = "/tmp/drone_voice_command.wav"
    wav_write(wav_path, SAMPLE_RATE, full_audio)

    # Send the WAV file to OpenAI Whisper and get the transcript
    print("Transcribing...")
    client     = OpenAI(api_key=openai_key)
    audio_file = open(wav_path, "rb")
    result     = client.audio.transcriptions.create(
        model    = "whisper-1",
        file     = audio_file,
        language = "en"
    )
    audio_file.close()

    # Return the transcribed text in lowercase so matching is easier
    transcript = result.text.strip().lower()
    print("You said: " + transcript)
    return transcript


def match_and_execute(transcript):
    # Takes the transcribed text and looks for keywords that match
    # a drone command. Checks more specific phrases first to avoid
    # confusion (e.g. "counter clockwise" before just "clockwise").
    # Executes the matched command and returns True, or returns
    # False if no command could be matched.

    # Split the transcript into individual words for easy checking
    words = transcript.split()

    # Check for emergency first - highest priority
    if "emergency" in words or "stop" in words:
        print("Command matched: emergency stop")
        emergency_stop()
        return True

    # Check for takeoff - look for common spoken variations
    if "takeoff" in words or "take" in words or "launch" in words or "fly" in words:
        print("Command matched: takeoff")
        takeoff()
        return True

    # Check for land - look for common spoken variations
    if "land" in words or "landing" in words or "descend" in words:
        print("Command matched: land")
        land()
        return True

    # Check counter-clockwise before clockwise to avoid a partial match
    if "counter" in words or "anticlockwise" in words or "anti" in words:
        print("Command matched: rotate counter-clockwise")
        rotate_counter_clockwise()
        return True

    # Check clockwise rotation
    if "clockwise" in words or "spin" in words:
        print("Command matched: rotate clockwise")
        rotate_clockwise()
        return True

    # Check forward movement
    if "forward" in words or "ahead" in words or "front" in words:
        print("Command matched: move forward")
        move_forward()
        return True

    # Check backward movement
    if "backward" in words or "back" in words or "reverse" in words or "backwards" in words:
        print("Command matched: move backward")
        move_backward()
        return True

    # Check left movement
    if "left" in words:
        print("Command matched: move left")
        move_left()
        return True

    # Check right movement
    if "right" in words:
        print("Command matched: move right")
        move_right()
        return True

    # Check upward movement - "up" is checked after takeoff to avoid confusion
    if "up" in words or "rise" in words or "higher" in words or "ascend" in words:
        print("Command matched: move up")
        move_up()
        return True

    # Check downward movement - "down" is checked after land to avoid confusion
    if "down" in words or "lower" in words or "sink" in words:
        print("Command matched: move down")
        move_down()
        return True

    # No keywords were recognised
    return False


def listen_for_command():
    # The full voice command pipeline:
    # 1. Record and transcribe what the user says
    # 2. Try to match the words to a drone command
    # 3. Execute the command or report that nothing matched

    if openai_key == "":
        print("No API key was entered. Voice commands are not available.")
        return

    # Record and transcribe
    transcript = record_and_transcribe()

    if transcript == "":
        print("No speech detected. Try again.")
        return

    # Try to match the transcript to a command
    matched = match_and_execute(transcript)

    if not matched:
        print("Could not match '" + transcript + "' to any drone command.")
        print("Try saying: takeoff, land, forward, backward, left, right,")
        print("            up, down, clockwise, counter clockwise, or stop.")


# ============================================================
# AI VISION TRACKING FUNCTIONS
# ============================================================

def capture_frame():
    # Takes a single photo from the Tello's front camera.
    # Returns the image as a numpy array (standard image format used by OpenCV).
    # The drone must be in the air and streaming before this is called.

    # Get the current video frame from the drone
    frame_reader = drone.get_frame_read()
    frame = frame_reader.frame

    return frame


def frame_to_base64(frame):
    # Converts an OpenCV image (numpy array) into a base64-encoded JPEG string.
    # This is the format that the OpenAI Vision API expects.

    # Encode the image as a JPEG in memory (not saved to disk)
    success, buffer = cv2.imencode(".jpg", frame)

    if not success:
        print("Failed to encode camera frame as JPEG.")
        return ""

    # Convert the raw bytes into a base64 string
    image_bytes  = buffer.tobytes()
    base64_image = base64.b64encode(image_bytes).decode("utf-8")

    return base64_image


def identify_target(client, base64_image):
    # Sends the drone's camera image to GPT-4o and asks it to name
    # the most obvious object it can see.
    # Returns the object name as a short string.

    print("Asking AI to identify what is in the frame...")

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64," + base64_image
                        }
                    },
                    {
                        "type": "text",
                        # Ask for a short, plain answer with no extra words
                        "text": (
                            "Look at this image from a drone camera. "
                            "What is the single most obvious object or subject you can see? "
                            "Reply with only 1 to 3 words. No punctuation."
                        )
                    }
                ]
            }
        ],
        max_tokens=20
    )

    # Extract the text answer from the response
    target_name = response.choices[0].message.content.strip().lower()
    return target_name


def get_target_position(client, base64_image, target_name):
    # Sends the drone's camera image to GPT-4o and asks where
    # the named target is sitting within the frame.
    # Returns one of these strings: "left", "right", "up", "down", "center"

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64," + base64_image
                        }
                    },
                    {
                        "type": "text",
                        # Ask for a single direction word only
                        "text": (
                            "This image is from a drone camera. "
                            "Where is the " + target_name + " located in the frame? "
                            "Reply with only ONE word from this list: "
                            "left, right, up, down, center. "
                            "No other words."
                        )
                    }
                ]
            }
        ],
        max_tokens=5
    )

    # Extract and clean the direction word
    direction = response.choices[0].message.content.strip().lower()

    # Make sure the answer is one of the valid options
    # If the model replied with something unexpected, default to center
    valid_directions = ["left", "right", "up", "down", "center"]
    if direction not in valid_directions:
        direction = "center"

    return direction


def recognise_and_fly():
    # The full AI vision tracking pipeline:
    #
    # 1. Start the drone camera stream
    # 2. Capture a frame and ask AI to identify the main object
    # 3. In a loop, keep capturing frames and asking the AI
    #    where the object is in the frame
    # 4. Nudge the drone left/right/up/down to centre the object
    # 5. Once centred, fly forward toward the object
    # 6. Repeat for TRACK_STEPS iterations then stop

    if openai_key == "":
        print("No API key was entered. Vision tracking is not available.")
        return

    client = OpenAI(api_key=openai_key)

    # Turn on the drone's video stream
    print("Starting camera stream...")
    drone.streamon()

    # Give the camera a moment to warm up
    time.sleep(2)

    # --- Step 1: Capture one frame and identify the target ---

    frame        = capture_frame()
    base64_image = frame_to_base64(frame)

    if base64_image == "":
        print("Could not read a frame from the drone camera.")
        drone.streamoff()
        return

    target_name = identify_target(client, base64_image)
    print("Target identified: " + target_name)
    print("The drone will now try to fly toward it.")

    # --- Step 2: Tracking loop ---
    # Each iteration: capture frame, find the target, adjust, move forward

    step = 0
    while step < TRACK_STEPS:

        print("")
        print("Tracking step " + str(step + 1) + " of " + str(TRACK_STEPS))

        # Capture a fresh frame from the camera
        frame        = capture_frame()
        base64_image = frame_to_base64(frame)

        if base64_image == "":
            print("Camera read failed. Stopping tracking.")
            break

        # Ask the AI where the target is in the frame right now
        direction = get_target_position(client, base64_image, target_name)
        print("Target position: " + direction)

        # Nudge the drone to centre the target before flying forward
        if direction == "left":
            # Target is on the left side - slide the drone left to centre it
            print("Adjusting: moving left to centre target...")
            drone.move_left(NUDGE_CM)

        elif direction == "right":
            # Target is on the right side - slide the drone right to centre it
            print("Adjusting: moving right to centre target...")
            drone.move_right(NUDGE_CM)

        elif direction == "up":
            # Target is high in the frame - rise to centre it
            print("Adjusting: moving up to centre target...")
            drone.move_up(NUDGE_CM)

        elif direction == "down":
            # Target is low in the frame - descend to centre it
            print("Adjusting: moving down to centre target...")
            drone.move_down(NUDGE_CM)

        elif direction == "center":
            # Target is centred - safe to fly forward toward it
            print("Target is centred. Moving forward...")
            drone.move_forward(MOVE_CM)

        # Short pause between steps so the drone has time to stabilise
        time.sleep(1)

        step += 1

    # Turn off the camera stream when tracking is done
    drone.streamoff()
    print("")
    print("Tracking complete after " + str(TRACK_STEPS) + " steps.")
    print("The drone has stopped. Use the menu to land when ready.")


# ============================================================
# MAIN MENU LOOP
# ============================================================

while True:

    print("")
    print("----------------------------------")
    print("  DRONE CONTROLLER MENU")
    print("----------------------------------")
    print("   1  Takeoff")
    print("   2  Land")
    print("   3  Move Forward")
    print("   4  Move Backward")
    print("   5  Move Left")
    print("   6  Move Right")
    print("   7  Move Up")
    print("   8  Move Down")
    print("   9  Rotate Clockwise")
    print("  10  Rotate Counter-Clockwise")
    print("  11  Emergency Stop")
    print("  12  Speak a Voice Command")
    print("  13  AI Vision - Recognise and Fly Toward Object")
    print("   0  Quit")
    print("----------------------------------")

    choice = input("Enter number: ").strip()

    if choice == "0":
        print("Quitting. Goodbye.")
        break
    elif choice == "1":
        takeoff()
    elif choice == "2":
        land()
    elif choice == "3":
        move_forward()
    elif choice == "4":
        move_backward()
    elif choice == "5":
        move_left()
    elif choice == "6":
        move_right()
    elif choice == "7":
        move_up()
    elif choice == "8":
        move_down()
    elif choice == "9":
        rotate_clockwise()
    elif choice == "10":
        rotate_counter_clockwise()
    elif choice == "11":
        emergency_stop()
    elif choice == "12":
        listen_for_command()
    elif choice == "13":
        recognise_and_fly()
    else:
        print("That is not a valid option. Please try again.")

    time.sleep(0.3)
