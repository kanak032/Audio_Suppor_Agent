"""
LLM Agent with RAG Tool Integration

Customer support agent using LangChain ReAct agent with ChromaDB RAG.
Uses Groq (free tier) or falls back to direct RAG-based responses.
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List
from langchain_core.tools import Tool
from langchain_core.prompts import PromptTemplate
import os
import logging

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Abstract base class for LLM agents."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.is_initialized = False
        self.chat_history = []
    
    @abstractmethod
    async def initialize(self) -> None:
        pass
    
    @abstractmethod
    async def process_query(self, text: str, **kwargs) -> str:
        pass
    
    @abstractmethod
    async def cleanup(self) -> None:
        pass


class CustomerSupportAgent(BaseAgent):
    """
    Customer Support Agent with RAG capabilities.
    Uses LangChain ReAct agent with ChromaDB for knowledge retrieval.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.llm = None
        self.agent = None
        self.agent_executor = None
        self.knowledge_base = None
        self._use_direct_rag = False
        
    async def initialize(self) -> None:
        """Initialize the customer support agent with LLM and RAG."""
        # Step 1: Set up knowledge base (ChromaDB)
        await self._setup_knowledge_base()
        
        # Step 2: Initialize LLM
        await self._initialize_llm()
        
        # Step 3: Create tools including RAG tool
        tools = await self._create_tools()
        
        # Step 4: Create agent
        await self._create_agent(tools)
        
        self.is_initialized = True
        logger.info("Customer Support Agent initialized successfully")
    
    async def _initialize_llm(self) -> None:
        """Initialize the LLM. Tries Groq (free), then OpenAI, then direct RAG."""
        # Try Groq first (free tier with generous limits)
        groq_key = os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY", "")
        if groq_key and groq_key != "your_llm_api_key_here":
            try:
                from langchain_groq import ChatGroq
                self.llm = ChatGroq(
                    api_key=groq_key,
                    model_name="llama-3.1-8b-instant",
                    temperature=0.7
                )
                logger.info("LLM initialized with Groq (llama-3.1-8b-instant)")
                return
            except ImportError:
                logger.warning("langchain-groq not installed")
            except Exception as e:
                logger.warning(f"Groq init failed: {e}")
        
        # Try OpenAI
        openai_key = os.getenv("OPENAI_API_KEY", "")
        if openai_key and openai_key != "your_openai_api_key_here":
            try:
                from langchain_openai import ChatOpenAI
                self.llm = ChatOpenAI(
                    api_key=openai_key,
                    model="gpt-3.5-turbo",
                    temperature=0.7
                )
                logger.info("LLM initialized with OpenAI (gpt-3.5-turbo)")
                return
            except ImportError:
                logger.warning("langchain-openai not installed")
            except Exception as e:
                logger.warning(f"OpenAI init failed: {e}")
        
        # Try Google Gemini
        google_key = os.getenv("GOOGLE_API_KEY", "")
        if google_key and google_key != "your_google_api_key_here":
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                self.llm = ChatGoogleGenerativeAI(
                    model="gemini-2.0-flash",
                    google_api_key=google_key,
                    temperature=0.7
                )
                logger.info("LLM initialized with Google Gemini")
                return
            except (ImportError, Exception) as e:
                logger.warning(f"Google Gemini init failed: {e}")
        
        # Fallback: direct RAG mode (no LLM needed)
        logger.warning("No LLM API key found. Using direct RAG mode (no LLM agent).")
        self._use_direct_rag = True
    
    async def _setup_knowledge_base(self) -> None:
        """Set up the knowledge base for RAG using ChromaDB."""
        try:
            import chromadb
            from sentence_transformers import SentenceTransformer
            import hashlib
            
            db_path = "./data/chroma_db"
            os.makedirs(db_path, exist_ok=True)
            
            self.chroma_client = chromadb.PersistentClient(path=db_path)
            collection_name = "customer_support_kb"
            
            try:
                self.collection = self.chroma_client.get_collection(collection_name)
                if self.collection.count() > 0:
                    print(f"Knowledge base already exists with {self.collection.count()} documents")
                    return
            except Exception:
                self.collection = self.chroma_client.create_collection(
                    name=collection_name,
                    metadata={"description": "Customer support knowledge base"}
                )
            
            knowledge_documents = self._get_customer_support_documents()
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            
            print(f"Ingesting {len(knowledge_documents)} documents into knowledge base...")
            
            documents = []
            metadatas = []
            ids = []
            
            for i, doc_data in enumerate(knowledge_documents):
                doc_id = f"doc_{i}_{hashlib.md5(doc_data['content'].encode()).hexdigest()[:8]}"
                documents.append(doc_data['content'])
                metadatas.append({
                    'category': doc_data['category'],
                    'title': doc_data['title'],
                    'doc_id': doc_id
                })
                ids.append(doc_id)
            
            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            
            print(f"Successfully ingested {len(documents)} documents into ChromaDB")
            
        except Exception as e:
            print(f"Error setting up knowledge base: {str(e)}")
            raise
    
    def _get_customer_support_documents(self) -> List[Dict[str, str]]:
        """Predefined customer support knowledge base - 16 documents."""
        return [
            {"title": "Return Policy Overview", "category": "returns",
             "content": "We offer a 30-day return policy for all products purchased from our store. Items must be in original condition with all tags and packaging intact. Returns are processed within 5-7 business days of receiving the returned item. Refunds are issued to the original payment method."},
            {"title": "Return Process Steps", "category": "returns",
             "content": "To initiate a return: 1) Log into your account and go to Order History, 2) Select the order and click 'Return Items', 3) Choose the items to return and reason, 4) Print the prepaid return label, 5) Pack items securely and attach the label, 6) Drop off at any UPS location or schedule pickup."},
            {"title": "Non-Returnable Items", "category": "returns",
             "content": "The following items cannot be returned: personalized or customized products, perishable goods, digital downloads, gift cards, intimate apparel, and items marked as final sale. Health and safety regulations prevent returns of opened cosmetics and personal care items."},
            {"title": "Shipping Methods and Times", "category": "shipping",
             "content": "We offer multiple shipping options: Standard shipping (5-7 business days, free on orders over $50), Express shipping (2-3 business days, $12.99), Next-day shipping (1 business day, $24.99). All orders placed before 2 PM EST ship the same day."},
            {"title": "International Shipping", "category": "shipping",
             "content": "We ship internationally to over 50 countries. International shipping takes 7-14 business days via DHL Express. Shipping costs vary by destination and are calculated at checkout. Customers are responsible for customs fees and import duties. Some restrictions apply to certain products and countries."},
            {"title": "Order Tracking", "category": "shipping",
             "content": "Once your order ships, you'll receive a tracking number via email. Track your package using the tracking number on our website or the carrier's website. You can also track orders by logging into your account and viewing Order History. Tracking updates may take 24 hours to appear."},
            {"title": "Contact Information", "category": "support",
             "content": "Customer support is available 24/7 via multiple channels: Phone: 1-800-HELP-NOW (1-800-435-7669), Email: support@company.com, Live chat on our website (available 6 AM - 12 AM EST), or submit a support ticket through your account dashboard."},
            {"title": "Response Times", "category": "support",
             "content": "Our support team response times: Live chat - immediate during business hours, Phone support - average wait time under 3 minutes, Email support - response within 4 hours during business days, Support tickets - response within 24 hours. Premium customers receive priority support with faster response times."},
            {"title": "Product Warranty", "category": "warranty",
             "content": "All products come with a manufacturer's warranty. Electronics have 1-year warranty covering defects and malfunctions. Apparel and accessories have 90-day warranty against material defects. Warranty claims require proof of purchase and must be initiated within the warranty period."},
            {"title": "Technical Support", "category": "technical",
             "content": "Free technical support is available for all electronic products. Our certified technicians provide assistance with setup, troubleshooting, and software issues. Technical support is available Monday-Friday 8 AM - 8 PM EST via phone or email. We also offer remote assistance for compatible devices."},
            {"title": "Account Management", "category": "account",
             "content": "Manage your account online: Update personal information and addresses, view order history and tracking, manage payment methods, set communication preferences, download invoices and receipts. Account changes may take up to 24 hours to reflect across all systems."},
            {"title": "Order Modifications", "category": "orders",
             "content": "Orders can be modified or canceled within 1 hour of placement if not yet processed. Contact customer service immediately to make changes. Once an order is processed and shipped, it cannot be modified. You can return unwanted items following our return policy."},
            {"title": "Payment Methods", "category": "payment",
             "content": "We accept all major credit cards (Visa, MasterCard, American Express, Discover), PayPal, Apple Pay, Google Pay, and Buy Now Pay Later options through Klarna and Afterpay. Gift cards and store credit can also be used for purchases. Payment is processed securely using 256-bit SSL encryption."},
            {"title": "Billing and Invoices", "category": "billing",
             "content": "Billing occurs when your order ships. You'll receive an email confirmation with invoice details. Invoices are available in your account under Order History. For business purchases, we can provide detailed invoices with tax information. Contact our billing department for any payment disputes or questions."},
            {"title": "Product Availability", "category": "products",
             "content": "Product availability is updated in real-time on our website. If an item shows as 'In Stock', it's available for immediate shipping. 'Limited Stock' means fewer than 10 items remaining. 'Pre-order' items will ship on the specified release date. Out of stock items can be added to your wishlist for restock notifications."},
            {"title": "Size and Fit Guide", "category": "products",
             "content": "Each product page includes detailed size charts and fit information. For apparel, we recommend checking measurements against our size guide rather than relying on size labels from other brands. If you're between sizes, we generally recommend sizing up. Our customer service team can provide personalized fit recommendations."}
        ]
    
    async def _create_tools(self) -> List[Tool]:
        """Create tools for the agent (kept for compatibility, but we use direct chain)."""
        return []
    
    async def _rag_search(self, query: str) -> str:
        """
        Embedding-based retrieval from ChromaDB.
        """
        if not hasattr(self, 'collection') or self.collection is None:
            return "Knowledge base not available."
        
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=3,
                include=['documents', 'metadatas', 'distances']
            )
            
            if not results['documents'] or not results['documents'][0]:
                return "I couldn't find relevant information for your query."
            
            documents = results['documents'][0]
            metadatas = results['metadatas'][0]
            distances = results['distances'][0]
            
            formatted_results = []
            for doc, meta, distance in zip(documents, metadatas, distances):
                if distance < 1.5:
                    formatted_results.append(
                        f"Source: {meta['title']} (Category: {meta['category']})\n{doc}"
                    )
            
            if not formatted_results:
                return "No highly relevant information found."
            
            return "\n\n".join(formatted_results)
            
        except Exception as e:
            return f"Error searching knowledge base: {str(e)}"
    
    async def _create_agent(self, tools: List[Tool]) -> None:
        """Create the RAG QA Chain using modern LangChain LCEL."""
        if self._use_direct_rag or self.llm is None:
            logger.info("Using direct RAG mode (no LLM agent)")
            return
        
        try:
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_core.output_parsers import StrOutputParser
            from langchain_core.runnables import RunnablePassthrough
            
            # Create a conversational RAG prompt with memory - optimized for VOICE
            prompt = ChatPromptTemplate.from_template(
                """You are a professional Zangoh customer support agent speaking over an audio call. 
BE DIRECT AND CONCISE.

STRICT RULES:
1. NO REPETITIVE GREETINGS. Jump straight to the information.
2. ONLY OUTPUT WORDS TO BE SPOKEN. Never include stage directions like "(Pause)", "(Wait for reply)", or any text in brackets.
3. If you've already greeted the user, do not say "Hello" again.
4. Use short, natural spoken sentences. Avoid lists.
5. If the user's question is unclear (e.g., due to a transcription error), ask for clarification naturally like a human would.

Previous conversation:
{chat_history}

Knowledge Context:
{context}

Customer Question: {question}

Direct Response (ready to be spoken):"""
            )
            
            # Build the LCEL chain
            self.agent_chain = (
                {
                    "context": lambda x: x["context"], 
                    "question": lambda x: x["question"],
                    "chat_history": lambda x: x["chat_history"]
                }
                | prompt
                | self.llm
                | StrOutputParser()
            )
            logger.info("RAG QA Chain with memory created successfully")
            
        except Exception as e:
            logger.warning(f"Failed to create RAG chain: {e}. Using direct RAG mode.")
            self._use_direct_rag = True
    
    async def process_query(self, text: str, **kwargs) -> str:
        """Process user query using the RAG chain with memory."""
        if not self.is_initialized:
            raise RuntimeError("Agent not initialized")
        
        # Step 1: Format chat history
        history_str = ""
        for turn in self.chat_history[-6:]:  # Last 3 rounds
            role = "Customer" if turn["role"] == "user" else "Agent"
            history_str += f"{role}: {turn['content']}\n"
        
        # Step 2: Fetch context from RAG
        context = await self._rag_search(text)
        
        # Step 3: Use the LLM to generate a conversational response
        if self._use_direct_rag or not hasattr(self, 'agent_chain'):
            return f"Based on our records: {context}"
        
        try:
            result = await self.agent_chain.ainvoke({
                "context": context,
                "question": text,
                "chat_history": history_str
            })
            
            # Update history
            self.chat_history.append({"role": "user", "content": text})
            self.chat_history.append({"role": "assistant", "content": result})
            
            return result
        except Exception as e:
            logger.error(f"Agent processing error: {e}")
            return "I'm sorry, I'm having trouble connecting to my database. Could you repeat that?"
    
    async def cleanup(self) -> None:
        """Cleanup agent resources."""
        self.llm = None
        self.agent_chain = None
        self.is_initialized = False