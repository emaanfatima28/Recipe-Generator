
import streamlit as st
import torch
from transformers import GPT2TokenizerFast, GPT2LMHeadModel
from pathlib import Path

st.set_page_config(
    page_title="AI Recipe Generator",
    page_icon="🍳",
    layout="wide"
)

st.markdown("""
    <style>
    .stButton>button {
        width: 100%;
        background-color: #800080;
        color: white;
        font-weight: bold;
        padding: 0.75rem 1rem;
        font-size: 1.1rem;
        border-radius: 8px;
        border: none;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #808080;
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .recipe-box {
        background-color: #f8f9fa;
        padding: 25px;
        border-radius: 12px;
        margin: 15px 0;
        border-left: 4px solid #FF6B6B;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .example-btn {
        margin: 5px;
    }
    h1 {
        color: #2c3e50;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    try:
        model_name = "emaanfatima28/recipe-generator-gpt2"
        tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
        model = GPT2LMHeadModel.from_pretrained(model_name)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        return tokenizer, model, device
    except Exception as e:
        st.error(f"❌ Error loading model from Hugging Face: {e}")
        st.stop()

@st.cache_resource
def load_model():
    try:
        model_path = Path("./gpt2_recipes")
        if model_path.exists():
            model_name = str(model_path)
        else:
            model_name = "emaanfatima28/recipe-generator-gpt2"

        tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
        model = GPT2LMHeadModel.from_pretrained(model_name)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        return tokenizer, model, device
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        st.stop()


def generate_recipe(prompt, tokenizer, model, device):
    try:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                do_sample=True,
                top_p=0.92,
                temperature=0.85,
                max_new_tokens=200,
                num_return_sequences=1,
                pad_token_id=tokenizer.pad_token_id,
                repetition_penalty=1.3,
                no_repeat_ngram_size=3
            )
        
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return generated_text
    except Exception as e:
        return f"Error generating recipe: {e}"

def format_recipe(text):
    if "Recipe:" in text:
        recipe_part = text.split("Recipe:", 1)[1].strip()
    else:
        recipe_part = text
    
    recipe_part = recipe_part.replace('["', '').replace('"]', '')
    recipe_part = recipe_part.replace('", "', '\n• ')
    recipe_part = recipe_part.replace('.,', '.')
    
    if '\n' in recipe_part and not recipe_part.startswith('•'):
        lines = recipe_part.split('\n')
        recipe_part = '\n'.join(['• ' + line.strip() if line.strip() else '' for line in lines])
    
    return recipe_part

def main():
    st.title("🍳 AI Recipe Generator")
    st.markdown("*Generate creative recipes using AI trained on thousands of recipes*")
    
    with st.spinner("Loading AI model..."):
        tokenizer, model, device = load_model()
    st.markdown("---")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📝 What would you like to cook?")
        
        input_type = st.radio(
            "Choose how to search:",
            ["🥘 By Ingredients", "🍽️ By Dish Name"],
            horizontal=True,
            label_visibility="collapsed"
        )
        
        prompt = ""
        
        if input_type == "🥘 By Ingredients":
            st.markdown("#### Enter your ingredients")
            ingredients = st.text_area(
                "List your ingredients (comma-separated):",
                placeholder="e.g., chicken, garlic, butter, lemon, thyme",
                height=120,
                label_visibility="collapsed"
            )
            if ingredients:
                prompt = f"Ingredients: {ingredients}\nRecipe:"
        
        else:  
            st.markdown("#### Enter a dish name")
            dish_name = st.text_input(
                "What dish do you want to make?",
                placeholder="e.g., Chocolate Lava Cake, Chicken Alfredo",
                label_visibility="collapsed"
            )
            if dish_name:
                prompt = f"Dish: {dish_name}\nRecipe:"
        
        st.markdown("")  
        generate_button = st.button("Generate Recipe", type="primary", use_container_width=True)
    
    with col2:
        st.header("🍲 Your Recipe")
        
        if generate_button:
            if 'example_prompt' in st.session_state:
                del st.session_state.example_prompt
            
            if not prompt or not prompt.strip():
                st.warning("⚠️ Please enter ingredients or a dish name first!")
            else:
                with st.spinner("👨‍🍳 Cooking up something delicious..."):
                    generated = generate_recipe(prompt, tokenizer, model, device)
                    
                    st.markdown("### Your Generated Recipe:")
                    formatted_recipe = format_recipe(generated)
                    
                    st.markdown(
                        f'<div class="recipe-box"><pre style="white-space: pre-wrap; font-family: inherit; margin: 0;">{formatted_recipe}</pre></div>',
                        unsafe_allow_html=True
                    )
                    
                    btn_col1, btn_col2 = st.columns(2)
                    
                    with btn_col1:
                        st.download_button(
                            label="📥 Download Recipe",
                            data=formatted_recipe,
                            file_name="generated_recipe.txt",
                            mime="text/plain",
                            use_container_width=True
                        )
                    
                    with btn_col2:
                        if st.button("🔄 Generate Another", use_container_width=True):
                            st.rerun()
                    
        else:
            st.info("👈 Enter your ingredients or dish name and click **Generate Recipe** to get started!")
            

if __name__ == "__main__":
    main()