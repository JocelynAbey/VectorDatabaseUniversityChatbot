from college_enquiry_chatbot.config import (
    data_path,
    model_path,
    vector_collection_name,
    vector_db_dir,
)
from college_enquiry_chatbot.core.rag import CollegeEnquiryRAGChatbot


def build_chatbot() -> CollegeEnquiryRAGChatbot:
    chatbot = CollegeEnquiryRAGChatbot(
        data_path=data_path(),
        model_path=model_path(),
        vector_db_path=vector_db_dir(),
        collection_name=vector_collection_name(),
    )
    chatbot.load_model()
    return chatbot