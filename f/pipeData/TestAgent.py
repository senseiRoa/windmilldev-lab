# requirements:
# langchain-openai
# langchain-community
# langgraph
# duckduckgo-search
# ddgs
# wmill

import os
import json
import logging
import traceback
import smtplib
from email.message import EmailMessage
from typing import TypedDict, Dict, Any, Literal

from wmill import get_variable

# --- Imports de LangChain y LangGraph ---
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.graph import StateGraph, START, END

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("WindmillAgentWorkflow")

class AgentState(TypedDict):
    topic: str
    research: str
    summary: str
    judge_score: int
    judge_reason: str
    attempts: int
    approved: bool
    email_sent: bool

def _get_var(name: str) -> str | None:
    val = os.getenv(name)
    if val:
        return val
    try:
        return get_variable(f"f/pipeData/{name}")
    except Exception as e:
        logger.warning("get_variable(%s) failed: %s", name, e)
    return None

def get_llm() -> ChatOpenAI:
    api_key = _get_var("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY no está configurada. Definila como variable de entorno "
            "o como Windmill Variable en f/pipeData/OPENROUTER_API_KEY antes de ejecutar."
        )
    model_name = _get_var("OPENROUTER_MODEL") or "nvidia/nemotron-3-ultra-550b-a55b:free"
    return ChatOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        model=model_name,
        temperature=0.3
    )

def coordinator(state: AgentState) -> AgentState:
    topic = (state.get("topic") or "").strip()
    if not topic:
        topic = "noticias de tecnología más relevantes de hoy"
    state["topic"] = topic
    logger.info(f"Iniciando flujo para el tema: {topic}")
    try:
        state["attempts"] = 0
        state["approved"] = False
        state["email_sent"] = False
        state["research"] = ""
        state["summary"] = "Error al generar el resumen."
        state["judge_score"] = 0
        state["judge_reason"] = ""
    except Exception as e:
        logger.error(f"Error en coordinator: {e}")
        logger.error(traceback.format_exc())
    return state

def research_agent(state: AgentState) -> AgentState:
    logger.info(f"Ejecutando búsqueda para el tema: {state['topic']}")
    try:
        search_tool = DuckDuckGoSearchRun()
        search_results = search_tool.run(state["topic"])
        state["research"] = search_results
    except Exception as e:
        logger.error(f"Error en research_agent: {e}")
        logger.error(traceback.format_exc())
        state["research"] = "No se pudo obtener información debido a un error en la búsqueda."
    return state

def summary_agent(state: AgentState) -> AgentState:
    logger.info(f"Generando resumen (Intento: {state['attempts'] + 1})")
    try:
        state["attempts"] += 1
        llm = get_llm()
        prompt = (
            "Resume la información.\n"
            "Máximo 10 bullets.\n"
            "Sin inventar información.\n"
            "Claro.\n"
            "Profesional.\n\n"
            f"Información a resumir:\n{state['research']}"
        )
        response = llm.invoke(prompt)
        state["summary"] = response.content
    except Exception as e:
        logger.error(f"Error en summary_agent: {e}")
        logger.error(traceback.format_exc())
        state["summary"] = "Error al generar el resumen."
    return state

def judge_agent(state: AgentState) -> AgentState:
    logger.info("Evaluando resumen con el juez")
    try:
        llm = get_llm()
        prompt = (
            "Debe evaluar: coherencia, claridad, exactitud, representación del texto original.\n"
            "Debe responder únicamente JSON con la siguiente estructura exacta:\n"
            "{\n \"score\": 9,\n \"reason\": \"...\"\n}\n\n"
            f"Texto original:\n{state['research']}\n\n"
            f"Resumen a evaluar:\n{state['summary']}"
        )
        response = llm.invoke(prompt)
        content = response.content.strip()
        if content.startswith("```json"):
            content = content[7:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        
        evaluation = json.loads(content)
        score = int(evaluation.get("score", 0))
        reason = str(evaluation.get("reason", ""))
        
        state["judge_score"] = score
        state["judge_reason"] = reason
        
        if score >= 8:
            state["approved"] = True
            logger.info(f"Resumen aprobado con score {score}")
        else:
            state["approved"] = False
            logger.info(f"Resumen rechazado con score {score}. Razón: {reason}")
    except Exception as e:
        logger.error(f"Error en judge_agent: {e}")
        logger.error(traceback.format_exc())
        state["judge_score"] = 0
        state["judge_reason"] = f"Error en la evaluación: {str(e)}"
        state["approved"] = False
    return state

def email_agent(state: AgentState) -> AgentState:
    logger.info("Enviando correo electrónico")
    try:
        smtp_server = _get_var("SMTP_SERVER") or "smtp.mailtrap.io"
        smtp_port = int(_get_var("SMTP_PORT") or "587")
        smtp_user = _get_var("SMTP_USER") or ""
        smtp_password = _get_var("SMTP_PASSWORD") or ""
        
        msg = EmailMessage()
        msg["Subject"] = "Resumen generado automáticamente"
        msg["From"] = smtp_user if smtp_user else "agent@windmill.dev"
        msg["To"] = "Andres308@mailinator.com"
        
        content = (
            f"Tema:\n{state['topic']}\n\n"
            f"Resumen:\n{state['summary']}\n\n"
            f"Score:\n{state['judge_score']}\n\n"
            f"Razón del juez:\n{state['judge_reason']}"
        )
        msg.set_content(content)
        
        if smtp_user and smtp_password:
            with smtplib.SMTP(smtp_server, smtp_port) as server:
                server.starttls()
                server.login(smtp_user, smtp_password)
                server.send_message(msg)
        else:
            logger.warning("Credenciales SMTP no configuradas. Simulando envío de correo.")
            
        state["email_sent"] = True
        logger.info("Correo enviado exitosamente")
    except Exception as e:
        logger.error(f"Error en email_agent: {e}")
        logger.error(traceback.format_exc())
        state["email_sent"] = False
    return state

def check_approval(state: AgentState) -> Literal["email_agent", "summary_agent"]:
    if state["approved"]:
        return "email_agent"
    if state["attempts"] >= 3:
        logger.warning("Se alcanzó el límite máximo de 3 intentos. Finalizando flujo sin aprobación.")
        return "email_agent"
    return "summary_agent"

def build_graph() -> Any:
    workflow = StateGraph(AgentState)
    
    workflow.add_node("coordinator", coordinator)
    workflow.add_node("research_agent", research_agent)
    workflow.add_node("summary_agent", summary_agent)
    workflow.add_node("judge_agent", judge_agent)
    workflow.add_node("email_agent", email_agent)
    
    workflow.add_edge(START, "coordinator")
    workflow.add_edge("coordinator", "research_agent")
    workflow.add_edge("research_agent", "summary_agent")
    workflow.add_edge("summary_agent", "judge_agent")
    
    workflow.add_conditional_edges(
        "judge_agent",
        check_approval,
        {
            "email_agent": "email_agent",
            "summary_agent": "summary_agent"
        }
    )
    
    workflow.add_edge("email_agent", END)
    
    return workflow.compile()

def main(topic: str) -> Dict[str, Any]:
    try:
        app = build_graph()
        initial_state = {
            "topic": topic,
            "research": "",
            "summary": "",
            "judge_score": 0,
            "judge_reason": "",
            "attempts": 0,
            "approved": False,
            "email_sent": False
        }
        final_state = app.invoke(initial_state)
        return {
            "topic": final_state.get("topic"),
            "summary": final_state.get("summary"),
            "score": final_state.get("judge_score"),
            "approved": final_state.get("approved"),
            "email_sent": final_state.get("email_sent")
        }
    except Exception as e:
        logger.error(f"Error crítico en main: {e}")
        logger.error(traceback.format_exc())
        return {
            "topic": topic,
            "summary": "Error crítico ejecutando el flujo.",
            "score": 0,
            "approved": False,
            "email_sent": False
        }
