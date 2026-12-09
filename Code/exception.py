"""Exception types and error handling for the simulation."""


class TrendSimException(Exception):
    """Base exception for TrendSim."""
    
    def __init__(self, message: str, details: dict = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}
        
    def __str__(self):
        if self.details:
            return f"{self.message} | Details: {self.details}"
        return self.message


class LLMException(TrendSimException):
    """Language model error."""
    
    def __init__(self, error_type: str, prompt: str = None, response: str = None):
        self.error_type = error_type
        self.prompt = prompt
        self.response = response
        
        message = f"LLM Error [{error_type}]"
        details = {}
        
        if prompt:
            details['prompt'] = prompt[:200] + '...' if len(prompt) > 200 else prompt
        if response:
            details['response'] = response[:200] + '...' if len(response) > 200 else response
            
        super().__init__(message, details)
        
    def __str__(self):
        base_msg = f"LLM error [{self.error_type}]"
        
        if self.error_type == 'Agent-Decision-Fail-Action-Code':
            return f"{base_msg}: Could not parse the action code. Response: {self.response[:100] if self.response else 'None'}"
        elif self.error_type == 'Agent-Decision-Fail':
            return f"{base_msg}: Invalid action code in the agent decision."
        elif self.error_type == 'Detailed-Comment-Index-None-Int':
            return f"{base_msg}: Expected an integer comment index, received: {self.response}"
        elif self.error_type == 'API-Call-Failed':
            return f"{base_msg}: API call failed."
        else:
            return super().__str__()


class SimulationException(TrendSimException):
    """Simulation error."""
    
    def __init__(self, error_type: str, **kwargs):
        self.error_type = error_type
        
        messages = {
            'Invalid-State': "Invalid state transition",
            'Agent-Not-Found': "Agent not found",
            'Time-System-Error': "Simulation clock error",
            'Configuration-Error': "Configuration error",
            'Data-Loading-Error': "Data loading error"
        }
        
        message = messages.get(error_type, f"Simulation error: {error_type}")
        super().__init__(message, kwargs)


class DataException(TrendSimException):
    """Input or output data error."""
    
    def __init__(self, error_type: str, file_path: str = None, **kwargs):
        self.error_type = error_type
        self.file_path = file_path
        
        messages = {
            'File-Not-Found': f"File not found: {file_path}",
            'Invalid-Format': f"Invalid file format: {file_path}",
            'Parse-Error': f"File parsing failed: {file_path}",
            'Write-Error': f"File write failed: {file_path}"
        }
        
        message = messages.get(error_type, f"Data error: {error_type}")
        details = {'file_path': file_path} if file_path else {}
        details.update(kwargs)
        
        super().__init__(message, details)


class EmotionException(TrendSimException):
    """Emotion subsystem error."""
    
    def __init__(self, error_type: str, agent_id: int = None, **kwargs):
        self.error_type = error_type
        self.agent_id = agent_id
        
        messages = {
            'Invalid-Emotion-Value': "Invalid emotion score",
            'Emotion-Update-Failed': "Emotion update failed",
            'Emotion-Analysis-Failed': "Emotion analysis failed",
            'Contagion-Error': "Contagion calculation failed"
        }
        
        message = messages.get(error_type, f"Emotion subsystem error: {error_type}")
        details = {'agent_id': agent_id} if agent_id is not None else {}
        details.update(kwargs)
        
        super().__init__(message, details)


class InterventionException(TrendSimException):
    """Intervention subsystem error."""
    
    def __init__(self, error_type: str, intervention_type: str = None, **kwargs):
        self.error_type = error_type
        self.intervention_type = intervention_type
        
        messages = {
            'Invalid-Intervention-Type': f"Invalid intervention type: {intervention_type}",
            'Intervention-Failed': "Intervention failed",
            'Trigger-Error': "Invalid intervention trigger",
            'Agent-Creation-Failed': "Could not create intervention agent"
        }
        
        message = messages.get(error_type, f"Intervention subsystem error: {error_type}")
        details = {'intervention_type': intervention_type} if intervention_type else {}
        details.update(kwargs)
        
        super().__init__(message, details)


def handle_exception(func):
    """Wrap a function with exception handling."""
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except TrendSimException as e:
            print(f'[TrendSim error] {e}')
            raise
        except Exception as e:
            print(f'[Unexpected error] {type(e).__name__}: {e}')
            raise TrendSimException(f"Unexpected error: {str(e)}")
    
    return wrapper