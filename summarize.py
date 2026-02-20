
import re
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_ollama import ChatOllama


#Getting the video Id using the regular expression
#the url is matched from ?v= and so there are 2 groups separated by () group1=?:v=complete_id, group2=complete_id (without the ?v part)
#if the video_id is retrieved then return the group1 and not group0. else return 0
def get_video_id(url):
    video_id_match = re.match(r"(?:v=|\/|embed\/|shorts\/)([0-9A-Za-z_-]{11}).*", url)
    if video_id_match:
        return video_id_match.group(1)
    return None

#summarizing with YouTubeTranscriptApi, fetches the transcript from the video
#this transcript then send to LLM model with maximum 20k characters to avoid overflow with context window
def summarize_video(url):
    video_id = get_video_id(url)
    if not video_id:
        return "Could not extract video Id"
    
    print(f"processing video ID: {video_id}...")

    try:
        ytt_api = YouTubeTranscriptApi()
        transcript_list = ytt_api.fetch(video_id).to_raw_data()

        full_text = " ".join([item['text'] for item in transcript_list])

        llm = ChatOllama(model="mistral")

        prompt = f"""
        You are an expert content summarizer.
        Read the following video transcript and provide a concise summary in 3 bullet points: 
        TRANSCRIPT:
        "{full_text[:20000]}"
        """

        print("Generating summary...")
        response = llm.invoke(prompt)
        return response.content
    
    except TranscriptsDisabled:
        return "Error: This video has no transcript"
    
    except Exception as e:
        return f"Error: {str(e)}"


link = input("Enter youtube video link: ")
summary = summarize_video(link)

print(f"\nSummary: \n{summary}")

