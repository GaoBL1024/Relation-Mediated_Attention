class EmailSender:
    """Compatibility interface for local-only review logging."""

    def __init__(self, exp_id: str, enable: bool):
        self.enable = False

    def send(self, subject, content):
        return None
