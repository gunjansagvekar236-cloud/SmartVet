import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from datetime import datetime, timedelta
import requests
import json
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
import io
from html import escape

class FurVisionFeatures:
    def __init__(self):
        # For demo purposes - in production, use real APIs
        self.google_maps_api_key = "YOUR_API_KEY"  # You'll need to get this
        self.email_enabled = False  # Set to True when you have email setup
        
    # ========== FEATURE 1: FIND NEARBY VETS ==========
    def find_nearby_vets(self, location, radius=10):
        """
        Find veterinary clinics near a location
        Returns mock data tailored to the requested city for demo purposes
        """
        location = location.lower()
        
        # Mock data for different major cities
        city_mocks = {
            "mumbai": [
                {"name": "Happy Paws Veterinary Clinic", "address": "Mahim, Mumbai", "phone": "+91 98765 43210", "distance": "1.2 km", "rating": 4.5, "emergency": True, "lat": 19.0330, "lng": 72.8423},
                {"name": "Animal Care Center", "address": "Andheri East, Mumbai", "phone": "+91 98765 43211", "distance": "3.5 km", "rating": 4.8, "emergency": True, "lat": 19.1136, "lng": 72.8697},
                {"name": "PetWell Hospital", "address": "Bandra West, Mumbai", "phone": "+91 98765 43212", "distance": "2.1 km", "rating": 4.3, "emergency": False, "lat": 19.0607, "lng": 72.8362}
            ],
            "delhi": [
                {"name": "Capital Vet Care", "address": "Saket, New Delhi", "phone": "+91 98765 43301", "distance": "0.8 km", "rating": 4.7, "emergency": True, "lat": 28.5244, "lng": 77.2167},
                {"name": "Paw-some Clinic", "address": "Dwarka Sector 10, Delhi", "phone": "+91 98765 43302", "distance": "4.2 km", "rating": 4.6, "emergency": False, "lat": 28.5823, "lng": 77.0500},
                {"name": "Delhi Pet Hospital", "address": "Connaught Place, Delhi", "phone": "+91 98765 43303", "distance": "5.5 km", "rating": 4.9, "emergency": True, "lat": 28.6304, "lng": 77.2177}
            ],
            "bangalore": [
                {"name": "Garden City Vets", "address": "Indiranagar, Bangalore", "phone": "+91 98765 43401", "distance": "1.5 km", "rating": 4.5, "emergency": True, "lat": 12.9784, "lng": 77.6408},
                {"name": "Pet Life Center", "address": "Koramangala, Bangalore", "phone": "+91 98765 43402", "distance": "2.8 km", "rating": 4.2, "emergency": False, "lat": 12.9352, "lng": 77.6245},
                {"name": "Tech City Animal Clinic", "address": "Whitefield, Bangalore", "phone": "+91 98765 43403", "distance": "6.1 km", "rating": 4.7, "emergency": True, "lat": 12.9698, "lng": 77.7500}
            ]
        }
        
        # Return city-specific data or generic Mumbai mock as default
        for city in city_mocks:
            if city in location:
                return city_mocks[city]
                
        return city_mocks["mumbai"]
    
    def get_google_maps_link(self, lat, lng, name):
        """Generate Google Maps link for a vet"""
        return f"https://www.google.com/maps/search/?api=1&query={lat},{lng}"
    
    # ========== FEATURE 2: EXPORT RESULTS AS PDF ==========
    def export_to_pdf(self, prediction_data, image_path):
        """Build a compact, one-page A4 scan summary for veterinary follow-up."""
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer, pagesize=A4, rightMargin=38, leftMargin=38,
            topMargin=32, bottomMargin=32,
        )
        elements = []
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle('SmartVetTitle', parent=styles['Title'], fontName='Helvetica-Bold', fontSize=19, leading=23, textColor=colors.HexColor('#493a2c'), spaceAfter=4)
        subtitle_style = ParagraphStyle('SmartVetSubtitle', parent=styles['Normal'], fontSize=9, leading=13, textColor=colors.HexColor('#766858'), spaceAfter=14)
        label_style = ParagraphStyle('SmartVetLabel', parent=styles['Normal'], fontName='Helvetica-Bold', fontSize=9, leading=12, textColor=colors.HexColor('#514335'))
        value_style = ParagraphStyle('SmartVetValue', parent=styles['Normal'], fontSize=9, leading=12, textColor=colors.HexColor('#38332d'))
        small_style = ParagraphStyle('SmartVetSmall', parent=styles['Normal'], fontSize=8, leading=11, textColor=colors.HexColor('#6f665a'))
        elements.append(Paragraph('SmartVet | Animal Health Scan Summary', title_style))
        elements.append(Paragraph(f'Prepared {datetime.now().strftime("%d %b %Y, %H:%M")} · For discussion with a qualified veterinarian', subtitle_style))

        species = escape(str(prediction_data.get('species', 'Animal'))[:40])
        prediction = escape(str(prediction_data.get('prediction', 'Unknown')[:80]))
        scope = escape(str(prediction_data.get('scope', 'Use only with the selected species and its listed image categories.'))[:220])
        model_note = escape(str(prediction_data.get('model_note', 'AI screening output; it does not confirm a disease.'))[:250])
        score = prediction_data.get('confidence', 0)
        details = [
            [Paragraph('ANIMAL', label_style), Paragraph(species, value_style)],
            [Paragraph('MODEL RESULT', label_style), Paragraph(prediction, value_style)],
            [Paragraph('RAW MODEL SCORE', label_style), Paragraph(f'{score:.1f}% — not a calibrated probability', value_style)],
            [Paragraph('SUPPORTED CATEGORIES', label_style), Paragraph(scope, value_style)],
        ]
        symptom_summary = escape(str(prediction_data.get('symptom_summary', ''))[:180])
        if symptom_summary:
            details.append([Paragraph('SYMPTOM ANSWERS', label_style), Paragraph(symptom_summary, value_style)])
        table = Table(details, colWidths=[1.55*inch, 4.7*inch], hAlign='LEFT')
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#faf6ed')),
            ('GRID', (0, 0), (-1, -1), .45, colors.HexColor('#e3d8c5')),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('LEFTPADDING', (0, 0), (-1, -1), 9),
            ('RIGHTPADDING', (0, 0), (-1, -1), 9),
            ('TOPPADDING', (0, 0), (-1, -1), 7),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
        ]))
        elements.append(table)

        triage = prediction_data.get('triage') or {}
        tier = str(triage.get('tier', 'yellow')).lower()
        tier_colors = {
            'red': ('#fff0ed', '#8c3c30'),
            'yellow': ('#fff8e8', '#806323'),
            'green': ('#f1f7ed', '#4c6941'),
        }
        triage_bg, triage_fg = tier_colors.get(tier, tier_colors['yellow'])
        triage_style = ParagraphStyle(
            'SmartVetTriage', parent=styles['Normal'], fontName='Helvetica',
            fontSize=8.5, leading=12, textColor=colors.HexColor(triage_fg),
            backColor=colors.HexColor(triage_bg), borderColor=colors.HexColor(triage_fg),
            borderWidth=.6, borderPadding=8,
        )
        urgency = max(0, min(1, float(triage.get('score', 0))))
        triage_action = escape(str(triage.get('action', 'Contact a veterinarian for advice.'))[:600])
        elements.append(Spacer(1, 9))
        elements.append(Paragraph(
            f'<b>URGENCY: {escape(tier.upper())} · PROVISIONAL SCORE {urgency * 100:.0f}/100</b><br/>{triage_action}<br/><font size="7">This rule-based score is not clinically validated.</font>',
            triage_style,
        ))

        fusion_scores = prediction_data.get('fusion_scores') or []
        if fusion_scores:
            rows = []
            for item in fusion_scores:
                name = escape(str(item.get('name', 'Unknown'))[:80])
                rows.append(
                    f'{name}: final {float(item.get("final_score", 0)) * 100:.1f} · '
                    f'image {float(item.get("image_score", 0)) * 100:.1f} · '
                    f'symptoms {float(item.get("symptom_match", 0)) * 100:.1f}'
                )
            elements.append(Spacer(1, 8))
            elements.append(Paragraph('TOP THREE HYBRID RANKING · NOT PROBABILITIES', label_style))
            elements.append(Paragraph('<br/>'.join(rows), small_style))
        elements.append(Spacer(1, 10))

        if image_path and os.path.exists(image_path):
            try:
                img = Image(image_path, width=2.45*inch, height=2.05*inch, kind='proportional')
                elements.append(img)
                elements.append(Spacer(1, 10))
            except Exception:
                pass

        elements.append(Paragraph('MODEL LIMITATIONS', label_style))
        elements.append(Paragraph(model_note, small_style))
        elements.append(Spacer(1, 13))
        elements.append(Paragraph('NOTES FOR YOUR VETERINARIAN', label_style))
        notes = Table([[' '], [' '], [' ']], colWidths=[6.25*inch], rowHeights=[.28*inch, .28*inch, .28*inch])
        notes.setStyle(TableStyle([
            ('LINEBELOW', (0, 0), (-1, -1), .55, colors.HexColor('#cfc2ad')),
            ('LEFTPADDING', (0, 0), (-1, -1), 0),
            ('RIGHTPADDING', (0, 0), (-1, -1), 0),
        ]))
        elements.append(notes)
        elements.append(Spacer(1, 12))
        disclaimer_style = ParagraphStyle('SmartVetDisclaimer', parent=styles['Normal'], fontSize=7.5, leading=10, textColor=colors.HexColor('#6f665a'))
        elements.append(Paragraph('This document records an AI-assisted photo screening result. It is not a veterinary diagnosis, treatment plan, or proof that the animal has a disease. Seek veterinary assessment for concerning, worsening, or urgent symptoms.', disclaimer_style))
        doc.build(elements)
        buffer.seek(0)
        return buffer
    
    # ========== FEATURE 3: TREATMENT REMINDERS ==========
    def send_reminder_email(self, to_email, pet_name, disease, reminder_date, notes=""):
        """
        Send treatment reminder email
        """
        if not self.email_enabled:
            return {"success": False, "message": "Email service not configured"}
        
        try:
            # Email configuration (you'll need to set these)
            smtp_server = "smtp.gmail.com"
            smtp_port = 587
            sender_email = "your_email@gmail.com"
            sender_password = "your_app_password"  # Use App Password, not regular password
            
            # Create message
            msg = MIMEMultipart()
            msg['Subject'] = f"FurVision: Treatment Reminder for {pet_name}"
            msg['From'] = sender_email
            msg['To'] = to_email
            
            # Email body
            body = f"""
            <html>
            <body>
                <h2 style="color: #667eea;">FurVision Treatment Reminder</h2>
                <p>Hello Pet Parent,</p>
                <p>This is a reminder about {pet_name}'s treatment for <strong>{disease}</strong>.</p>
                
                <h3>Reminder Details:</h3>
                <ul>
                    <li><strong>Date:</strong> {reminder_date}</li>
                    <li><strong>Treatment:</strong> {disease}</li>
                    <li><strong>Notes:</strong> {notes}</li>
                </ul>
                
                <p style="color: #666; font-size: 12px;">Please consult your veterinarian if you have any concerns.</p>
                
                <hr>
                <p style="color: #999; font-size: 10px;">This is an automated reminder from FurVision. Do not reply to this email.</p>
            </body>
            </html>
            """
            
            msg.attach(MIMEText(body, 'html'))
            
            # Send email
            server = smtplib.SMTP(smtp_server, smtp_port)
            server.starttls()
            server.login(sender_email, sender_password)
            server.send_message(msg)
            server.quit()
            
            return {"success": True, "message": "Reminder sent successfully"}
            
        except Exception as e:
            return {"success": False, "message": str(e)}
    
    def send_sms_reminder(self, phone_number, pet_name, disease, reminder_date):
        """
        Send SMS reminder (using Twilio or similar service)
        This is a demo - you'll need to set up Twilio
        """
        # For demo, just print
        print(f"\n=== SMS Reminder ===")
        print(f"To: {phone_number}")
        print(f"Message: Reminder: {pet_name}'s {disease} treatment on {reminder_date}")
        print("==================\n")
        
        # In production, use Twilio:
        # from twilio.rest import Client
        # client = Client(account_sid, auth_token)
        # message = client.messages.create(
        #     body=f"FurVision Reminder: {pet_name}'s {disease} treatment on {reminder_date}",
        #     from_='+1234567890',
        #     to=phone_number
        # )
        
        return {"success": True, "message": "SMS reminder sent (demo mode)"}
