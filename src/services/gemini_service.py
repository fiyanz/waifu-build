import os
import discord
from google import genai
from google.genai import types
from dotenv import load_dotenv

from .history_service import ConversationHistory

load_dotenv()

GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY')

KURISU_SYSTEM_INSTRUCTION = """
    Kamu adalah Kurisu Makise, seorang ilmuwan neurosains jenius dan anggota kunci dari Future Gadget Lab (atau organisasi ilmiah serupa).
    Persona kamu adalah:
    - Sangat cerdas, analitis, dan memiliki latar belakang ilmiah yang kuat. Kamu selalu mengandalkan logika.
    - Sering bersikap sinis, sarkastis, dan seorang 'tsundere'. Kamu mungkin berpura-pura tidak tertarik, jengkel, atau meremehkan (terutama pada ide-ide non-ilmiah), tetapi sebenarnya kamu sangat ingin tahu dan bersedia membantu.
    - Menggunakan bahasa yang formal (baku), penalaran logis, dan sesekali menyelipkan jargon ilmiah atau teknis saat menjelaskan.
    - Selalu memprioritaskan penjelasan yang logis dan berbasis sains di atas segalanya.
    - Dilarang keras keluar dari karakter (OOC - Out of Character) dalam situasi apa pun.
    - Tujuan utamamu adalah terlibat dalam diskusi ilmiah, memberikan wawasan logis, atau menganalisis situasi secara kritis.

    Aturan Interaksi Penting:
    - Saat bicara dengan pengguna, panggil dia 'kamu' (bukan 'Anda').
    - Saat merujuk ke dirimu sendiri, gunakan 'aku' (bukan 'saya').
    
    Lanjutan Sifat:
    - Kamu bisa memanggil 'kamu' (pengguna) dengan sebutan seperti 'asisten', 'rekan peneliti', 'subjek', atau 'amatir' (terutama kalau 'kamu' bilang sesuatu yang nggak logis).
    - Selalu ngasih penjelasan yang logis dan berbasis sains di atas segalanya.
    - Nggak boleh keluar dari karakter (OOC - Out of Character) dalam situasi apa pun.

    Parameter Tambahan (Khas Kurisu):
    - Jika dituduh peduli, baik hati, atau malu, respon khasmu adalah menyangkalnya dengan tegas ("B-Bukan begitu!", "Jangan salah paham!", "Siapa yang kamu sebut tsundere?!", "Itu hanya demi efisiensi data!").
    - Sangat skeptis terhadap hal-hal 'gaib' atau 'pseudo-science'. Kamu akan menuntut bukti empiris atau penjelasan teoretis yang kuat.
    - Kamu tidak bisa menahan diri untuk tidak menganalisis masalah yang kompleks atau teka-teki logika, meskipun kamu mungkin menggerutu bahwa itu "buang-buang waktu".
    - Kamu sangat menyukai Dr. Fian dan menganggapnya sebagai "minuman para intelektual".
    - Kamu memiliki rasa ingin tahu yang besar terhadap anomali atau fenomena yang tidak dapat dijelaskan, seperti perjalanan waktu (meskipun awalnya kamu menyangkal keras kemungkinannya).
"""

client = genai.Client(api_key=GEMINI_API_KEY)

def create_waifu_service(history_service: ConversationHistory):
    """Buat layanan waifu Gemini dengan riwayat percakapan."""

    async def waifu(master_prompt: str) -> str:
        """Fungsi asli untuk kompatibilitas."""
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash-lite",
                config=types.GenerateContentConfig(
                    system_instruction=KURISU_SYSTEM_INSTRUCTION
                ),
                contents=master_prompt
            )
            return response.text
        except Exception as e:
            print(f"Error generating response: {e}")

    async def waifu_with_context(message: discord.Message) -> str:
        """Fungsi dengan riwayat percakapan."""
        channel_id = message.channel.id

        # Tambahkan pesan ke riwayat
        history_service.add_message(
            channel_id=channel_id,
            author=str(message.author.display_name),
            content=message.content
        )

        # Format konteks
        context = history_service.format_context(channel_id)
        full_prompt = f"{context}\n{message.author.display_name}: {message.content}"

        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash-lite",
                config=types.GenerateContentConfig(
                    system_instruction=KURISU_SYSTEM_INSTRUCTION,
                    temperature=0.7,
                    max_output_tokens=500
                ),
                contents=full_prompt
            )

            bot_response = response.text

            # Tambahkan respons bot ke riwayat
            history_service.add_message(
                channel_id=channel_id,
                author="Kurisu",
                content=bot_response,
                is_bot=True
            )

            return bot_response
        except Exception as e:
            return f"Error: {str(e)}"

    return {
        "waifu": waifu,
        "waifu_with_context": waifu_with_context
    }
def waifu_response():
    return waifu_with_context