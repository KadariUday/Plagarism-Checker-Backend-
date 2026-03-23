import os
from typing import Dict, List, TypedDict
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Pick a valid key from GEMINI_API_KEY or GEMINI_API_KEYS
g_key = os.getenv("GEMINI_API_KEY")
if not g_key:
    raw_keys = os.getenv("GEMINI_API_KEYS", "")
    if raw_keys:
        g_key = raw_keys.split(",")[0].strip()

os.environ["GOOGLE_API_KEY"] = g_key or ""
os.environ["PINECONE_API_KEY"] = os.getenv("PINECONE_API_KEY", "")

# Define State Schema
class GraphState(TypedDict):
    document_id: str
    chunks: List[str]
    suspected_chunks: List[Dict]
    web_results: List[Dict]
    evaluated_flags: List[Dict]

def chunk_analyzer_node(state: GraphState):
    """
    Embeds document chunks and checks against Pinecone index for semantic similarity.
    """
    chunks = state.get("chunks", [])
    suspected_chunks = []
    
    if os.environ.get("PINECONE_API_KEY") and chunks:
        try:
            embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
            vectorstore = PineconeVectorStore(index_name="smart-originality", embedding=embeddings)
            
            for chunk in chunks:
                docs = vectorstore.similarity_search_with_score(chunk, k=1)
                if docs and docs[0][1] > 0.85:
                    suspected_chunks.append({
                        "text": chunk,
                        "similarity": round(docs[0][1] * 100, 2),
                        "source": docs[0][0].metadata.get("source_url", "Pinecone Database")
                    })
        except Exception as e:
            # We don't bubble Pinecone errors because local MVP test likely doesn't have the index set up yet
            print(f"Pinecone VectorStore skipped entirely: {e}")
            
    return {"suspected_chunks": suspected_chunks}

def contextual_evaluator_node(state: GraphState):
    """
    Determines if it's direct copy, AI generated, or acceptable paraphrase.
    """
    chunks = state.get("chunks", [])
    suspected_chunks = state.get("suspected_chunks", [])
    evaluated_flags = []
    
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        evaluated_flags.append({
            "type": "Setup Error",
            "text": "Gemini API Key is missing in .env file.",
            "similarity": 100.0,
            "source": "System"
        })
        return {"evaluated_flags": evaluated_flags}

    try:
        # Added max_retries to permanently fix flaky API connections
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1, max_retries=5, timeout=60)
        handled_texts = set()
        
        # 1. Evaluate Pinecone chunks
        for item in suspected_chunks:
            prompt = (
                f"Analyze this text chunk: '{item['text']}'. "
                f"It is a semantic match with our database. "
                "Is this a 'Contextual Match', a 'Direct Plagiarism', or 'Acceptable Common Phrase'? "
                "Respond with ONLY ONE of those three categories and nothing else."
            )
            response = llm.invoke(prompt)
            evaluated_flags.append({
                "type": response.content.strip()[:30],
                "text": item['text'],
                "similarity": item['similarity'],
                "source": item['source']
            })
            handled_texts.add(item['text'])
            
        # 2. Evaluate unindexed chunks
        for idx, chunk in enumerate(chunks):
            if chunk in handled_texts: continue
            if idx > 3: break # Prevent rate limits
            if len(chunk.split()) < 10: continue

            prompt = f"""You are a plagiarism and AI-detector. Check if the following text contains generic AI output (like "digital landscape", "synergize") OR exact copies from famous public texts.
Text: '{chunk}'

Respond STRICTLY in this exact format (do not use Markdown):
FLAGGED: YES
TYPE: AI Generated
SCORE: 90
SOURCE: AI Language Model

If it's totally unique and human, output: FLAGGED: NO
"""
            response = llm.invoke(prompt).content.strip().upper()
            
            if "FLAGGED: YES" in response:
                match_type = "AI Generated / Plagiarized"
                score = 85.0
                source = "AI Language Model"
                
                # Parse
                for line in response.split('\n'):
                    line_clean = line.strip().upper()
                    if line_clean.startswith("TYPE:"): 
                        match_type = line.split(":", 1)[1].strip()
                    if line_clean.startswith("SCORE:"): 
                        try: score = float(line.split(":", 1)[1].strip())
                        except: pass
                    if line_clean.startswith("SOURCE:"): 
                        source = line.split(":", 1)[1].strip()
                    
                evaluated_flags.append({
                    "type": match_type.title()[:30],
                    "text": chunk,
                    "similarity": score,
                    "source": source.title()[:60]
                })

    except Exception as e:
        # BUBBLE ERROR TO FRONTEND UI
        evaluated_flags.append({
            "type": "API Authentication Error",
            "text": f"Error calling Google Gemini APIs: {str(e)[:150]}... Please check your billing or API Key.",
            "similarity": 100.0,
            "source": "System API"
        })
        
    return {"evaluated_flags": evaluated_flags}

def citation_generator_node(state: GraphState):
    return {}

# Build LangGraph Workflow
workflow = StateGraph(GraphState)
workflow.add_node("chunk_analyzer", chunk_analyzer_node)
workflow.add_node("contextual_evaluator", contextual_evaluator_node)
workflow.add_node("citation_generator", citation_generator_node)

workflow.set_entry_point("chunk_analyzer")
workflow.add_edge("chunk_analyzer", "contextual_evaluator")
workflow.add_edge("contextual_evaluator", "citation_generator")
workflow.add_edge("citation_generator", END)

agent_executor = workflow.compile()

def run_agentic_pipeline(document_id: str, text_chunks: List[str]):
    initial_state = GraphState(
        document_id=document_id,
        chunks=text_chunks,
        suspected_chunks=[],
        web_results=[],
        evaluated_flags=[]
    )
    final_state = agent_executor.invoke(initial_state)
    return {"status": "success", "flags": final_state.get("evaluated_flags", [])}
