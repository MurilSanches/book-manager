import app

app.demo.launch(
    server_name="0.0.0.0",
    server_port=7861,
    share=False,
    theme=app.theme,
    css=app.APP_CSS,
    footer_links=[],
)
