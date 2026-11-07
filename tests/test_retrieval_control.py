from qlora_support.lexical import bm25


def test_bm25_uses_training_paraphrases_and_not_review_metadata():
    docs = [
        {
            "document_id": "a",
            "title": "Delivery",
            "text": "Shipping times depend on location.",
            "retrieval_queries": ["Hindi pa dumating ang order"],
            "review_note": "reset password",
        },
        {
            "document_id": "b",
            "title": "Login",
            "text": "Reset password in the app.",
            "retrieval_queries": ["Nakalimutan ang password"],
        },
    ]
    assert bm25("Hindi dumating order", docs)[0]["document_id"] == "a"
    assert bm25("reset password", docs)[0]["document_id"] == "b"
    assert bm25("zzzz", docs) == []
    assert bm25("order", []) == []
