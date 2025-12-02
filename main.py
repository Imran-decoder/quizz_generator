import os
import json
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware  # Keep this for Frontend connection
from pydantic import BaseModel
from pymongo import MongoClient
from bson import ObjectId
import google.generativeai as genai
from dotenv import load_dotenv

# --- Configuration ---
load_dotenv()

app = FastAPI(title="Gemini Quiz Generator API")

# --- CORS Setup ---
# We keep this so your Frontend (React/Flutter) can actually talk to this hosted API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows any website/app to connect
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Database Setup ---
mongo_uri = os.getenv("MONGO_URI")
client = MongoClient(mongo_uri)
db = client["career-advisor"]
users_collection = db["userdetails"]

# --- Gemini AI Setup ---
genai.configure(api_key=os.getenv("GEMINI_API"))

# Using the correct model name
model = genai.GenerativeModel('gemini-2.5-flash')


# --- Pydantic Models ---
class QuizRequest(BaseModel):
    user_id: str


# --- Routes ---

@app.post("/api/generate-quiz")
async def generate_quiz_endpoint(payload: QuizRequest):
    """
    Generates a personalized quiz. No password required.
    """

    # 3. Fetch User from MongoDB
    try:
        if not ObjectId.is_valid(payload.user_id):
            raise HTTPException(status_code=400, detail="Invalid User ID format")

        user_oid = ObjectId(payload.user_id)

        user_doc = users_collection.find_one({
            "$or": [{"_id": user_oid}, {"user": user_oid}]
        })

        if not user_doc:
            raise HTTPException(status_code=404, detail="User not found")

    except Exception as e:
        print(f"DB Error: {e}")
        raise HTTPException(status_code=500, detail="Database connection failed")

    # 4. Prepare Context Data
    career_goal = user_doc.get("careerGoal", "General Tech")
    skills = user_doc.get("skills", [])
    education = user_doc.get("education", {}).get("highestQualification", "N/A")
    interestSectors = user_doc.get("interestSectors", [])

    quiz_responses = user_doc.get("quizResponses", [])
    learning_context = [
        f"- {q['question']}: {q['answer']}"
        for q in quiz_responses
        if q.get('category') in ['learning', 'goals']
    ]

    # 5. Construct the Prompt
    prompt = f"""
    Act as an expert Quiz Generator. Create a quiz for a student with this profile:
    Description: The previous quiz is based on the ikigai method to find their best career.
    Now, using previous quiz and user profile details, generate a personalized quiz to align with the best possible course.

    PROFILE:
    - Career Goal: {career_goal}
    - Skills: {', '.join(skills)}
    - Education: {education}
    - Interest in: {interestSectors}

    Previous Quiz Context:
    {chr(10).join(learning_context)}

    TASK:
    Generate 10 multiple-choice questions (MCQs) specifically based on the details above.

    OUTPUT FORMAT:
    Return strictly JSON using this schema:
    {{
      "quiz_title": "string",
      "questions": [
        {{
          "id": integer,
          "question_text": "string",
          "options": ["string", "string", "string", "string"],
        }}
      ]
    }}
    """

    # 6. Call Gemini
    try:
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json"
            )
        )

        quiz_data = json.loads(response.text)

        return {
            "status": "success",
            "user_id": str(user_doc["_id"]),
            "data": quiz_data
        }

    except Exception as e:
        print(f"Gemini API Error: {e}")
        raise HTTPException(status_code=502, detail="Failed to generate quiz, AI provider error")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)