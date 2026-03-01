import os

from dotenv import load_dotenv

load_dotenv()

from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from firecrawl import FirecrawlApp
from openai import AzureOpenAI
from pydantic import BaseModel

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    url: Optional[str] = None
    text: Optional[str] = None


# Initialize clients using .env
firecrawl_app = FirecrawlApp(api_key=os.getenv("FIRECRAWL_API_KEY"))

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")
subscription_key = os.getenv("AZURE_OPENAI_API_KEY")
api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")

openai_client = AzureOpenAI(
    api_version=api_version,
    azure_endpoint=endpoint,
    api_key=subscription_key,
)

with open("master_prompt.txt", "r") as f:
    MASTER_PROMPT_TEMPLATE = f.read()

SYSTEM_INSTRUCTIONS = f"""You are an expert ghostwriter and linguist. Analyze the provided text from a specific author and generate a highly specific "ToneProfile" using the EXACT text format below.

Do NOT include XML tags like <system_role> or <style_blueprint>. Just output the plain text format with your analysis filled into the bracketed / bracket-less placeholders.

Here is the exact format you must output:

{MASTER_PROMPT_TEMPLATE}
"""


@app.post("/analyze")
async def analyze_tone(req: AnalyzeRequest):
    content_to_analyze = ""
    page_metadata = {
        "title": None,
        "description": None,
        "favicon": None,
        "url": req.url,
    }

    if req.url:
        try:
            print(f"DEBUG: Attempting to scrape URL: {req.url}")
            scrape_result = firecrawl_app.scrape(req.url, formats=["markdown"])
            content_to_analyze = getattr(scrape_result, "markdown", "")

            if hasattr(scrape_result, "metadata"):
                meta = scrape_result.metadata
                page_metadata["title"] = getattr(
                    meta, "title", getattr(meta, "og_title", None)
                )
                page_metadata["description"] = getattr(
                    meta, "description", getattr(meta, "og_description", None)
                )
                page_metadata["favicon"] = getattr(meta, "favicon", None)

            print(
                f"DEBUG: Scrape successful. Scraped {len(content_to_analyze)} characters."
            )
        except Exception as e:
            print(f"DEBUG: Firecrawl exception: {e}")
            raise HTTPException(
                status_code=500, detail=f"Firecrawl scrape failed: {str(e)}"
            )

    elif req.text:
        content_to_analyze = req.text

    if not content_to_analyze:
        print("DEBUG: Content to analyze is empty.")
        raise HTTPException(status_code=400, detail="Must provide url or text")

    try:
        print(
            f"DEBUG: Calling Azure OpenAI with {len(content_to_analyze)} characters of content."
        )
        response = openai_client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_INSTRUCTIONS,
                },
                {
                    "role": "user",
                    "content": f"Analyze the tone of the following text:\\n\\n{content_to_analyze}",
                },
            ],
            max_completion_tokens=16384,
            model=deployment,
        )
        print("DEBUG: OpenAI call successful.")
        return {
            "result": response.choices[0].message.content,
            "metadata": page_metadata,
        }
    except Exception as e:
        print(f"DEBUG: OpenAI exception: {e}")
        raise HTTPException(status_code=500, detail=f"OpenAI analysis failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port)
