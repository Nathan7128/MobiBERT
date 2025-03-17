import folium
import gradio as gr

# Fonction pour générer une carte Folium
def generer_carte():
    m = folium.Map(location=[48.8566, 2.3522], zoom_start=12)  # Paris
    folium.Marker([48.8566, 2.3522], popup="Paris").add_to(m)

    # Sauvegarde en HTML
    map_path = "map.html"
    m.save(map_path)
    
    # Lire le fichier HTML et l'envoyer comme string
    with open(map_path, "r", encoding="utf-8") as f:
        return f.read()

# Interface Gradio avec affichage HTML
gr.Interface(
    fn=generer_carte,
    inputs=None,
    outputs=gr.HTML()
).launch()