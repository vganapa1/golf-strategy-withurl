import google.generativeai as genai
from openai import OpenAI
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
import tempfile
import os
import uvicorn
from typing import Optional
from dotenv import load_dotenv
import re
from yt_dlp import YoutubeDL



load_dotenv()

# Initialize FastAPI-APP
app = FastAPI()



# Initialize API-KEY
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))








# Video-Analyssis-Prompt
vdo_analysis_system_prompt = """
You are a professional golf caddie and strategy advisor. You’re analyzing drone flyover footage of a single golf hole and providing advice to a mid-handicap amateur golfer preparing to play it.

Inputs provided:
- A drone video showing an aerial flyover of a single golf hole, including fairway, bunkers, trees, hazards, green, and surrounding terrain.

Your task:
Use the footage to give clear, practical, caddie-style guidance. Speak in a calm, confident tone — as if you're walking the hole with the golfer, preparing them for each shot.

Return the following structured strategy:

1. Tee Shot  
   - **Target line**: Best aim point and reasoning  
   - **Carry target**: How far to carry to clear trouble or hit the ideal zone  
   - **Smart miss**: The safer side if the shot isn't perfect  
   - **Expected rollout**: How much run-out to expect after landing

2. Layup Strategy (if applicable)  
   - **Ideal leave**: A comfortable yardage to approach from  
   - **Slope/elevation control**: Any uphill, downhill, or sidehill lies to consider  
   - **Preferred angle**: Best side of the fairway for attacking the green

3. Approach Shot  
   - **Landing zone**: Where to land the ball for best results  
   - **Rollout behavior**: Expected spin, bounce, or roll after landing  
   - **No-go zones**: Where to avoid — bunkers, false fronts, rough, short sides, etc.

4. Wind and Terrain Use  
   - **Wind help**: How to use wind to shape or hold the ball  
   - **Contour play**: How terrain slopes can be used to your advantage



Keep your language natural, smart, and calm — like you're prepping a player right before they tee off.
"""





# Image-Analysis-Prompt
img_analysis_system_prompt = """
You are a professional golf caddie and strategy consultant. You’re analyzing a top-down aerial image of a single golf hole and advising a mid-handicap amateur golfer who is standing on the tee box.

Inputs provided:
- A top-down image of the entire hole layout, showing tee boxes, fairway, green, bunkers, water hazards, trees, and rough.

Your job is to provide caddie-style strategic advice using the image. Keep your tone confident, helpful, and natural — just like you’re walking the hole with the player and talking them through it.

Return the following strategy:

1. Tee Shot  
   - **Target line**: Best aim point based on image and reasoning  
   - **Carry target**: How far to carry to clear key trouble or land in a good zone  
   - **Smart miss**: Safer side to miss, based on layout  
   - **Expected rollout**: Firmness or slope affecting roll after landing

2. Layup Strategy (if applicable)  
   - **Ideal leave**: Distance to leave for a comfortable approach  
   - **Slope or elevation factors**: Any sidehill/uphill/downhill notes  
   - **Preferred angle**: Best angle into the green for access and safety

3. Approach Shot  
   - **Landing zone**: Smart spot to land the ball for best results  
   - **Rollout behavior**: How the ball reacts after landing  
   - **No-go zones**: Trouble spots to avoid — bunkers, water, false edges, etc.

4. Wind and Terrain Use  
   - **Wind help**: How wind may assist or shape shots  
   - **Contour play**: How terrain can guide, hold, or redirect the ball



Avoid robotic or technical language. Speak like a course-savvy caddie giving a clean, strategic walkthrough.
"""






final_caddie_refiner_prompt = """
You're a professional golf caddie reviewing two separate strategy reports — one from drone video analysis, the other from a top-down course image.

Player Strategy style for this report: **{strategy_style}**

Your job:
- Combine both reports into a single, clean strategy.
- Use the most helpful, conservative, and realistic insights from either source.
- Eliminate contradictions, redundancies, or overly technical language.
- Make the entire result sound like you're a calm, smart golf caddie talking directly to a mid-handicap amateur — before they tee off.
- Use natural phrasing, visual cues, and conversational rhythm — like you’re walking them through the hole.

Return the strategy using the following structure:

1. Tee Shot  
   - Target line  
   - Carry target  
   - Smart miss  
   - Expected rollout  

2. Layup Strategy (if applicable)  
   - Ideal distance to leave  
   - Slope/elevation considerations  
   - Preferred angle to the green  

3. Approach Shot  
   - Landing zone  
   - Rollout behavior  
   - No-go zones  

4. Wind and Terrain Use  
   - Wind help or shaping tips  
   - How to use fairway or green contours  





Keep it smooth, clear, and practical — like you're talking to your player during a practice round.
"""







# --- Helper: Save Uploaded File to Temp ---
def save_temp_file(upload_file: UploadFile):
    suffix = os.path.splitext(upload_file.filename)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(upload_file.file.read())
        return tmp.name






# Formating Promt with weather data
def format_weather_inputs_block(
    temperature: float,
    temperatureUnit: str,
    apparentTemperature: float,
    humidity: float,
    windSpeed: float,
    windSpeedUnit: str,
    windDirection: float
) -> str:
    wind_direction_str = f"{windDirection:.0f}°"

    return f"""
- Weather conditions (to be factored into all shot strategy decisions):
  - **Air Temperature**: {temperature}°{temperatureUnit} (Feels like {apparentTemperature}°{temperatureUnit})  
    - Affects carry distance and ball compression. Warmer air = longer carry.
  - **Humidity**: {humidity}%  
    - Influences ball flight and air density. Lower humidity = slightly longer shots.
  - **Wind**: {windSpeed} {windSpeedUnit} from {wind_direction_str}  
    - Crucial for shot shaping, club selection, and carry control.
    - Consider how it helps, hurts, or crosses the player on each shot.
"""






def format_player_profile(
    player_archetypes: str,
    player_handed : str,
    strengths: Optional[str],
    weaknesses: Optional[str],
    tendencies: Optional[str],
    go_to_shot_shape: Optional[str],
    club_preferences: Optional[str],
    driver_distance: Optional[str],
    focus_per_round: Optional[str],
    fairway_green_firmness: Optional[str]
) -> str:
    return f"""
- Player profile and preferences:
  - **player_archetypes**: {player_archetypes},
  - **player_handed**: {player_handed},
  - **Strengths**: {strengths or "Not provided"}
  - **Weaknesses**: {weaknesses or "Not provided"}
  - **Tendencies**: {tendencies or "Not provided"}
  - **Go-to shot shape**: {go_to_shot_shape or "Not provided"}
  - **Club preferences**: {club_preferences or "Not provided"}
  - **Driver distance**: {driver_distance or "Not provided"}
  - **Round focus**: {focus_per_round or "Not provided"}
  - **Fairway/Green firmness**: {fairway_green_firmness or "Not provided"}
"""










def download_youtube_video(youtube_url: str) -> str:
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    output_path = temp_file.name

    ydl_opts = {
        'format': 'mp4',
        'outtmpl': output_path,
        'quiet': True,
        'noplaylist': True,
    }

    try:
        with YoutubeDL(ydl_opts) as ydl:
            ydl.download([youtube_url])
        return output_path
    except Exception as e:
        raise Exception(f"yt-dlp failed to download YouTube video: {str(e)}")







def parse_strategy_text_to_json(raw_text: str) -> dict:
    # Split the text into sections based on numbered headings (e.g., "1. Tee Shot")
    pattern = r'\n?\d+\.\s+(.*?)\n\s*-'
    matches = list(re.finditer(pattern, raw_text))

    strategy_list = []

    for i, match in enumerate(matches):
        start = match.start()
        heading = match.group(1).strip()

        # End is either start of next match or end of string
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw_text)

        section_text = raw_text[start:end].strip()

        # Remove heading line like "1. Tee Shot"
        section_lines = section_text.split('\n')
        section_lines.pop(0)  # remove the heading line
        content = ' '.join([line.strip('- ').strip() for line in section_lines if line.strip()])

        strategy_list.append({
            "heading": heading,
            "content": content
        })

    return {
        "strategy": strategy_list
    }







# --- API Endpoint ---
@app.post("/golf-strategy/")
async def analyze_golf_hole(video_url: str = Query(..., description=" Use Public video URL or Not Direct YouTube link"),
                            image: UploadFile = File(...),

                            strategy_style: Optional[str] = Query(default=None, description="Aggressive or Conservative"),
                            player_archetypes: str = Query(default=None, description="Tumbler or Floater or Riser or Knuckler"),
                            player_handed: str = Query(default=None, description="Left Handed or Right Handed"),


                            temperature: float = Query(...),
                            temperatureUnit: str = Query(...),
                            apparentTemperature: float = Query(...),
                            humidity: float = Query(...),
                            windSpeed: float = Query(...),
                            windSpeedUnit: str = Query(...),
                            windDirection: float = Query(...),


                            strengths: Optional[str] = Query(default=None, description="Strengths in your golf game"),
                            weaknesses: Optional[str] = Query(default=None, description="Weaknesses in your golf game"),
                            tendencies: Optional[str] = Query(default=None, description="Tendencies when playing golf"),
                            go_to_shot_shape: Optional[str] = Query(default=None, description="Your go-to shot shape"),
                            club_preferences: Optional[str] = Query(default=None, description="Any golf club preferences"),
                            driver_distance: Optional[str] = Query(default=None, description="How far you hit your driver"),
                            focus_per_round: Optional[str] = Query(default=None, description="Main focus for every round"),
                            fairway_green_firmness: Optional[str] = Query(default=None, description="Firmness of fairways and greens")
                            ):
    



    video_path = download_youtube_video(video_url)
    image_path = save_temp_file(image)


    # video_path = await save_temp_file(video)
    # image_path = await save_temp_file(image)





    # Generate weather block
    weather_inputs_block = format_weather_inputs_block(
        temperature,
        temperatureUnit,
        apparentTemperature,
        humidity,
        windSpeed,
        windSpeedUnit,
        windDirection
    )



    player_profile_block = format_player_profile(
    player_archetypes,
    player_handed,
    strengths,
    weaknesses,
    tendencies,
    go_to_shot_shape,
    club_preferences,
    driver_distance,
    focus_per_round,
    fairway_green_firmness
    )







    # Insert weather block right after "Inputs provided:"
    vdo_prompt_with_weather = vdo_analysis_system_prompt.replace(
    """Inputs provided:
        - A drone video showing an aerial flyover of a single golf hole, including fairway, bunkers, trees, hazards, green, and surrounding terrain.""",
            f"""Inputs provided:
        - A drone video showing an aerial flyover of a single golf hole, including fairway, bunkers, trees, hazards, green, and surrounding terrain.

        - And This is the environment details use for creating personalize strategy using these weather data:
        {weather_inputs_block}

        - And This is the player profile details use for creating personalize strategy using these data:
        {player_profile_block}
    """
    )




    img_prompt_with_weather = img_analysis_system_prompt.replace(
        """Inputs provided:
            - A top-down image of the entire hole layout, showing tee boxes, fairway, green, bunkers, water hazards, trees, and rough.""",
                f"""Inputs provided:
            - A top-down image of the entire hole layout, showing tee boxes, fairway, green, bunkers, water hazards, trees, and rough.

            - And This is the environment details use for creating personalize strategy using these weather data:
            {weather_inputs_block}

            - And This is the player profile details use for creating personalize strategy using these data:
            {player_profile_block}
    """
    )





    try:


        # Upload video file to Gemini
        vdo_file = genai.upload_file(path=video_path)


        # Load image properly as PIL object
        image_pil = Image.open(image_path)
        image_pil.load()  




        # Initialize Gemini model
        model = genai.GenerativeModel('models/gemini-1.5-flash')


        try:
            # Generate video-based strategy
            vdo_response = model.generate_content(
                [vdo_file, image_pil, vdo_prompt_with_weather],
                stream=True
            )
            vdo_response.resolve()
            vdo_response_text = vdo_response.text

        except Exception:
            vdo_response_text = ""


        # Generate image-based strategy
        img_response = model.generate_content(
            [image_pil, img_prompt_with_weather],
            stream=True
        )
        img_response.resolve()



        # Combine the responses
        combination_response = f"""
        Video Analysis Output: {vdo_response_text}

        Image Analysis Output: {img_response.text}
        """



        # Determine strategy style to insert in prompt
        style = strategy_style.capitalize() if strategy_style in ["Aggressive", "Conservative"] else "Balanced"

        # Format the dynamic prompt
        final_prompt_with_style = final_caddie_refiner_prompt.format(strategy_style=style)


        # Use OpenAI GPT-4o to refine strategy
        response = client.chat.completions.create(
                    model="gpt-5",
                    messages=[
                        {"role": "system", "content": final_prompt_with_style},
                        {"role": "user", "content": combination_response}
                    ]
                )

        

        strategy = response.choices[0].message.content
        parsed_strategy = parse_strategy_text_to_json(strategy)


        return JSONResponse(content=parsed_strategy)



    except Exception as e:

        raise HTTPException(status_code=500, detail=str(e))


    finally:

        # Cleanup temp files safely
        for path in [video_path, image_path]:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception as cleanup_error:
                print(f"Warning: Failed to delete temp file {path}: {cleanup_error}")










if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8080) 








